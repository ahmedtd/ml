//go:build unix

package array

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
)

// MappedCheckpoint is a model's weights, in one safetensors file or split
// between several (shards), each mapped into memory as MappedSafeTensors.
type MappedCheckpoint struct {
	// Tensors are the tensors of all of the files, by name.
	Tensors map[string]SafeTensorInfo

	files []*MappedSafeTensors
	file  map[string]*MappedSafeTensors // the file of each tensor
}

// MapCheckpoint maps a checkpoint. path is a safetensors file, or a
// directory as Hugging Face's models have them: with shards listed in one
// index (such as model.safetensors.index.json), or else model.safetensors,
// diffusion_pytorch_model.safetensors, or its only safetensors file. Close
// unmaps it.
func MapCheckpoint(path string) (*MappedCheckpoint, error) {
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !st.IsDir() {
		return mapFiles([]string{path})
	}
	indexes, err := filepath.Glob(filepath.Join(path, "*.safetensors.index.json"))
	if err != nil {
		return nil, err
	}
	if len(indexes) == 0 {
		for _, name := range []string{"model.safetensors", "diffusion_pytorch_model.safetensors"} {
			if _, err := os.Stat(filepath.Join(path, name)); err == nil {
				return mapFiles([]string{filepath.Join(path, name)})
			}
		}
		files, err := filepath.Glob(filepath.Join(path, "*.safetensors"))
		if err != nil {
			return nil, err
		}
		if len(files) != 1 {
			return nil, fmt.Errorf("%s has %d safetensors files, and no index or model.safetensors; want one", path, len(files))
		}
		return mapFiles(files)
	}
	if len(indexes) > 1 {
		return nil, fmt.Errorf("%s has %d safetensors indexes; want one", path, len(indexes))
	}
	index, err := os.ReadFile(indexes[0])
	if err != nil {
		return nil, err
	}
	var idx struct {
		WeightMap map[string]string `json:"weight_map"`
	}
	if err := json.Unmarshal(index, &idx); err != nil {
		return nil, fmt.Errorf("%s: %w", indexes[0], err)
	}
	var paths []string
	for _, name := range idx.WeightMap {
		if filepath.Base(name) != name {
			return nil, fmt.Errorf("%s names a file %q outside the directory", indexes[0], name)
		}
		p := filepath.Join(path, name)
		if !slices.Contains(paths, p) {
			paths = append(paths, p)
		}
	}
	if len(paths) == 0 {
		return nil, fmt.Errorf("%s lists no files", indexes[0])
	}
	slices.Sort(paths)
	return mapFiles(paths)
}

func mapFiles(paths []string) (*MappedCheckpoint, error) {
	var files []*MappedSafeTensors
	for _, p := range paths {
		f, err := MapSafeTensors(p)
		if err != nil {
			for _, f := range files {
				f.Close()
			}
			return nil, err
		}
		files = append(files, f)
	}
	c, err := CheckpointOf(files...)
	if err != nil {
		c.Close()
		return nil, err
	}
	return c, nil
}

// CheckpointOf returns the checkpoint made of files, which it takes over:
// Close closes them, even if there's an error.
func CheckpointOf(files ...*MappedSafeTensors) (*MappedCheckpoint, error) {
	c := &MappedCheckpoint{Tensors: map[string]SafeTensorInfo{}, files: files, file: map[string]*MappedSafeTensors{}}
	for _, f := range files {
		for name, info := range f.Tensors {
			if _, ok := c.Tensors[name]; ok {
				return c, fmt.Errorf("tensor %q is in more than one file", name)
			}
			c.Tensors[name] = info
			c.file[name] = f
		}
	}
	return c, nil
}

// Alias adds a tensor named name, which is the tensor src, sharing its
// memory. That's for reading checkpoints whose tensors are named differently
// than a model expects.
func (c *MappedCheckpoint) Alias(name, src string) error {
	f, err := c.fileOf(src)
	if err != nil {
		return err
	}
	if _, ok := c.Tensors[name]; ok {
		return fmt.Errorf("tensor %q already exists", name)
	}
	f.Tensors[name] = f.Tensors[src]
	c.Tensors[name] = f.Tensors[src]
	c.file[name] = f
	return nil
}

func (c *MappedCheckpoint) fileOf(name string) (*MappedSafeTensors, error) {
	f, ok := c.file[name]
	if !ok {
		return nil, fmt.Errorf("no tensor named %q", name)
	}
	return f, nil
}

// View16 is MappedSafeTensors.View16 for the file with the tensor.
func (c *MappedCheckpoint) View16(name string) ([]uint16, string, error) {
	f, err := c.fileOf(name)
	if err != nil {
		return nil, "", err
	}
	return f.View16(name)
}

// View32 is MappedSafeTensors.View32 for the file with the tensor.
func (c *MappedCheckpoint) View32(name string) ([]float32, error) {
	f, err := c.fileOf(name)
	if err != nil {
		return nil, err
	}
	return f.View32(name)
}

// View8 is MappedSafeTensors.View8 for the file with the tensor.
func (c *MappedCheckpoint) View8(name string) ([]uint8, error) {
	f, err := c.fileOf(name)
	if err != nil {
		return nil, err
	}
	return f.View8(name)
}

// ReadAF32 is SafeTensorsFile.ReadAF32 for the file with the tensor.
func (c *MappedCheckpoint) ReadAF32(name string) (*AF32, error) {
	f, err := c.fileOf(name)
	if err != nil {
		return nil, err
	}
	return f.ReadAF32(name)
}

// ReadBytes is SafeTensorsFile.ReadBytes for the file with the tensor: it
// reads the tensor's raw bytes, in whatever dtype, into dst.
func (c *MappedCheckpoint) ReadBytes(name string, dst []byte) error {
	f, err := c.fileOf(name)
	if err != nil {
		return err
	}
	return f.ReadBytes(name, dst)
}

// Close unmaps the files.
func (c *MappedCheckpoint) Close() error {
	var errs []error
	for _, f := range c.files {
		errs = append(errs, f.Close())
	}
	c.files = nil
	return errors.Join(errs...)
}
