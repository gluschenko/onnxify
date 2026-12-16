#if NET5_0_OR_GREATER
global using Float16 = System.Half;
#else
global using Float16 = Onnxify.Abstractions.Data.Numerics.Float16;
#endif
