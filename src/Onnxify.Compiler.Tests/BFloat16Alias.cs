#if NET11_0_OR_GREATER
global using BFloat16 = System.Numerics.BFloat16;
#else
global using BFloat16 = Onnxify.Abstractions.Data.Numerics.BFloat16;
#endif
global using Onnxify.Abstractions.Helpers;
