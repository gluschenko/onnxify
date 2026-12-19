using System.Text;

namespace Onnxify.Compiler.Operators.Helpers;

internal sealed class CompilerCSharpCodeBuilder
{
    private readonly StringBuilder _builder = new();

    public int Indent { get; set; }

    public void Line(string? value = null)
    {
        if (value is null)
        {
            _builder.AppendLine();
            return;
        }

        _builder.Append(' ', Indent * 4);
        _builder.AppendLine(value);
    }

    public override string ToString()
    {
        return _builder.ToString();
    }
}
