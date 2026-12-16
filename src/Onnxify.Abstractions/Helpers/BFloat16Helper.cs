using System.Runtime.InteropServices;

namespace Onnxify.Abstractions.Helpers;

internal static class BFloat16Helper
{
    public static BFloat16 FromSingle(float value)
    {
#if NET11_0_OR_GREATER
        return (BFloat16)value;
#else
        return new BFloat16(value);
#endif
    }

    public static BFloat16 FromEncoded(ushort value)
    {
#if NET11_0_OR_GREATER
        return MemoryMarshal.Read<BFloat16>(MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref value, 1)));
#else
        return BFloat16.FromEncoded(value);
#endif
    }

    public static ushort ToEncoded(BFloat16 value)
    {
#if NET11_0_OR_GREATER
        return MemoryMarshal.Read<ushort>(MemoryMarshal.AsBytes(MemoryMarshal.CreateReadOnlySpan(ref value, 1)));
#else
        return value.Value;
#endif
    }

    public static float ToSingle(BFloat16 value)
    {
#if NET11_0_OR_GREATER
        return (float)value;
#else
        return value.ToSingle();
#endif
    }
}
