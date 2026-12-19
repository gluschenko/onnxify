namespace Onnxify.Compiler.Operators;

internal static class CompilerTorchSharpCall
{
    public static string Format(string methodName, IReadOnlyList<string> arguments)
    {
        var formattedArguments = string.Join(
            "," + Environment.NewLine,
            arguments
        );
        var result = $"{methodName}({Environment.NewLine}{formattedArguments}{Environment.NewLine})";

        return result;
    }
}
