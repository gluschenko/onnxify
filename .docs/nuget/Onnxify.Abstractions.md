# Onnxify.Abstractions

`Onnxify.Abstractions` contains shared numeric value types used by the Onnxify package family. It can be referenced directly when working with types such as `Onnxify.Abstractions.Data.Numerics.BFloat16` without using ONNX model APIs.

## Install

```bash
dotnet add package Onnxify.Abstractions
```

## Included Types

- Low-precision floating-point types including `Float16`, `BFloat16`, `Float4E2M1`, and the ONNX float8 formats.
- `Complex64` and `Complex128`.
- Packed integer types `Int2`, `Int4`, `UInt2`, and `UInt4`.
- `Onnxify.Abstractions.Helpers.MathHelper.Frexp(...)` for low-precision numeric encoding.

The package targets .NET Standard 2.0, .NET 8, .NET 10, and .NET 11. Runtime compatibility support is internal and is not part of the public API.

