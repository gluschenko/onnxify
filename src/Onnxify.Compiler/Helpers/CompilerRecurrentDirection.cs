namespace Onnxify.Compiler.Helpers;

internal static class CompilerRecurrentDirection
{
    public static bool IsSupported(string direction)
    {
        var result = direction switch
        {
            "forward" => true,
            "reverse" => true,
            "bidirectional" => true,
            _ => false,
        };

        return result;
    }
}
