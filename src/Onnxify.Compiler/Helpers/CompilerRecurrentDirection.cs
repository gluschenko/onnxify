using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Helpers;

internal static class CompilerRecurrentDirection
{
    public static string PrintTorchSharpHelper()
    {
        var builder = new CompilerCSharpCodeBuilder();
        builder.Line("private static int GetOnnxDirectionCount(string direction)");
        builder.Line("{");
        builder.Indent++;
        builder.Line("switch (direction)");
        builder.Line("{");
        builder.Indent++;
        builder.Line("case \"forward\": return 1;");
        builder.Line("case \"reverse\": return 1;");
        builder.Line("case \"bidirectional\": return 2;");
        builder.Line("default: throw new NotSupportedException($\"ONNX recurrent direction '{direction}' is not supported.\");");
        builder.Indent--;
        builder.Line("}");
        builder.Indent--;
        builder.Line("}");
        builder.Line();
        builder.Line("private static bool IsOnnxDirectionReversed(string direction, int directionIndex)");
        builder.Line("{");
        builder.Indent++;
        builder.Line("switch (direction)");
        builder.Line("{");
        builder.Indent++;
        builder.Line("case \"forward\": return false;");
        builder.Line("case \"reverse\": return true;");
        builder.Line("case \"bidirectional\": return directionIndex == 1;");
        builder.Line("default: throw new NotSupportedException($\"ONNX recurrent direction '{direction}' is not supported.\");");
        builder.Indent--;
        builder.Line("}");
        builder.Indent--;
        builder.Line("}");

        return builder.ToString();
    }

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
