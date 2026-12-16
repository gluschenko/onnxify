## 0.4.0

- Replaced the dependency on `Onnxify` with `Onnxify.Abstractions` for shared numeric types and implemented safetensors dtype mapping against the package's own `DataType` enum.
- Added .NET Standard 2.0 support, using `Onnxify.Abstractions.Data.Numerics.Float16` there and the platform `System.Half` on modern .NET.
- Added runtime-typed `SetTensor(...)` and shared `Onnxify.Abstractions.Data.Numerics.BFloat16` support in generic `Set<T>(...)` and `Get<T>(...)` APIs.
- Updated the package version for the coordinated Onnxify 0.4.0 release.

## 0.3.11

- Updated the package version for the coordinated Onnxify 0.3.11 release.

## 0.3.9

- Aligned the package version with the 0.3.9 Onnxify package family release.

## 0.3.6

- Aligned the package version with the 0.3.6 Onnxify package family release.

## 0.3.5

- Aligned the package version with the 0.3.5 Onnxify package family release.

## 0.3.3

- Kept the safetensors package aligned with the TorchSharp integration changes that allow safetensors state helpers to work with any `torch.nn.Module` subclass.

## 0.3.2

- Aligned the package version with the 0.3.2 Onnxify package family release.

## 0.3.0

- Aligned the package version with the 0.3.0 Onnxify package family release.

## 0.2.0

- Aligned the package version with the 0.2.0 Onnxify package family release.

## 0.1.2

- Added a generic `SafeTensors` value API with `Set<T>(...)`, `Get<T>(...)`, and `Remove(...)` so callers can store supported CLR arrays without manually marshaling bytes into `TensorView`.
- Added async file helpers with `LoadFromFileAsync(...)`, `SerializeToFileAsync(...)`, and `SaveToFileAsync(...)`.
- Added round-trip coverage for all supported generic value element types.

## 0.1.1

- Aligned the package version with the 0.1.1 Onnxify package family release.

## 0.0.0.1

- Initial release
