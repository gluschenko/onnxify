using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

internal sealed class ConvTransposeOperator() : CompilerOperator<Onnxify.ConvTranspose>(CompilerOperatorIdentity.Onnx("ConvTranspose"))
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.nn.functional.conv_transpose2d")];
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 3;
    protected override bool AllowsEmptyOptionalInputs => true;
    public override IReadOnlyList<string> AttributeNames { get; } = ["auto_pad", "dilations", "group", "kernel_shape", "output_padding", "output_shape", "pads", "strides"];
    protected override string PrintTorchSharp(Onnxify.ConvTranspose node, CompilerSourceSpan? span)
    {
        if (node.AutoPad is not (null or "NOTSET" or "VALID") || node.OutputShape is not null)
        {
            throw Unsupported(span, "ConvTranspose supports explicit two-dimensional parameters and auto_pad NOTSET or VALID.");
        }
        var pads = node.Pads ?? [0L, 0L, 0L, 0L];
        if (pads.Length is not (2 or 4) || pads.Length == 4 && (pads[0] != pads[2] || pads[1] != pads[3]))
        {
            throw Unsupported(span, "ConvTranspose requires symmetric two-dimensional padding.");
        }
        var padding = pads.Length == 2 ? pads : pads.Take(2).ToArray();
        var bias = node.B is null
            ? "null"
            : CompilerCSharpNaming.Identifier(node.B.Name);
        var result = CompilerTorchSharpCall.Format(
            methodName: "torch.nn.functional.conv_transpose2d",
            arguments:
            [
                $"input: {CompilerCSharpNaming.Identifier(node.X.Name)}",
                $"weight: {CompilerCSharpNaming.Identifier(node.W.Name)}",
                $"bias: {bias}",
                $"strides: {Longs(node.Strides ?? [1, 1])}",
                $"padding: {Longs(padding)}",
                $"output_padding: {Longs(node.OutputPadding ?? [0, 0])}",
                $"dilation: {Longs(node.Dilations ?? [1, 1])}",
                $"groups: {node.Group ?? 1}L",
            ]
        );

        return result;
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        if (context.CallName != "torch.nn.functional.conv_transpose2d" || context.Invocation is not { Arguments.Count: >= 2 and <= 8 } call)
        {
            return false;
        }
        var args = call.Arguments;
        var input = context.RequireTensorReference(args[0], OnnxName);
        var weight = context.RequireTensorReference(args[1], OnnxName);
        var bias = args.Count > 2 && args[2] is not CompilerLiteralExpression { Literal: CompilerNullLiteral }
            ? context.RequireTensorReference(args[2], OnnxName)
            : null;
        var strides = ReadPair(3, 1, "ConvTranspose stride");
        var padding = ReadPair(4, 0, "ConvTranspose padding");
        var outputPadding = ReadPair(5, 0, "ConvTranspose output_padding");
        var dilations = ReadPair(6, 1, "ConvTranspose dilation");
        var groups = args.Count > 7 ? StaticInt64Vector.ReadScalar(args[7], context, "ConvTranspose groups") : 1;
        var options = new Onnxify.ConvTransposeInputOutputOptions
        {
            X = new OnnxEdge(input.Name),
            W = new OnnxEdge(weight.Name),
            B = bias is null ? null : new OnnxEdge(bias.Name),
            Strides = strides,
            Pads = [padding[0], padding[1], padding[0], padding[1]],
            OutputPadding = outputPadding,
            Dilations = dilations,
            Group = groups,
            Y = context.RequireSingleOutputEdge(this),
        };
        context.AddOperation(
            compilerOperator: this,
            node: new Onnxify.ConvTranspose("conv_transpose", options),
            span: expression.Span
        );
        return true;

        long[] ReadPair(int index, long fallback, string description)
        {
            if (args.Count <= index || args[index] is CompilerLiteralExpression { Literal: CompilerNullLiteral })
            {
                return [fallback, fallback];
            }

            var value = args[index] is CompilerArrayExpression
                ? StaticInt64Vector.ReadVector(args[index], context, description)
                : [StaticInt64Vector.ReadScalar(args[index], context, description)];
            var result = value.Length switch
            {
                1 => [value[0], value[0]],
                2 => value,
                _ => throw context.Unsupported(args[index], $"{description} must be scalar or contain two elements."),
            };

            return result;
        }
    }

    private static string Longs(IEnumerable<long> values)
    {
        var result = "new long[] { " + string.Join(", ", values.Select(static value => $"{value}L")) + " }";

        return result;
    }
}
