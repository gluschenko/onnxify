using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::pad")]
[CompilerTorchOperator("aten::constant_pad_nd")]
internal sealed class PadOperator() : CompilerOperator<Onnxify.Pad>(CompilerOperatorIdentity.Onnx("Pad"))
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.nn.functional.pad")];
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 4;
    protected override bool AllowsEmptyOptionalInputs => true;
    public override IReadOnlyList<string> AttributeNames { get; } = ["mode", "pads", "value"];
    protected override string PrintTorchSharp(Onnxify.Pad node, CompilerSourceSpan? span)
    {
        var mode = node.Mode ?? "constant";
        if (mode is not ("constant" or "reflect" or "edge" or "replicate" or "circular"))
        {
            throw Unsupported(span, $"Pad mode '{mode}' is unsupported.");
        }
        var value = node.ConstantValue is null ? "null" : CompilerCSharpNaming.Identifier(node.ConstantValue.Name);
        var result = CompilerTorchSharpCall.Format(
            methodName: "PadTensor",
            arguments:
            [
                $"input: {CompilerCSharpNaming.Identifier(node.Data.Name)}",
                $"pads: {CompilerCSharpNaming.Identifier(node.Pads.Name)}",
                $"constantValue: {value}",
                $"mode: \"{mode}\"",
            ]
        );

        return result;
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (context.CallName != "torch.nn.functional.pad" || context.Invocation is not { Arguments.Count: 2 or 3 } call)
        {
            return false;
        }
        var input = context.RequireTensorReference(call.Arguments[0], OnnxName);
        var pads = StaticInt64Vector.ReadVector(call.Arguments[1], context, "Pad values");
        var mode = call.Arguments.Count == 3
            && call.Arguments[2] is CompilerLiteralExpression { Literal: CompilerStringLiteral modeLiteral }
                ? modeLiteral.Value
                : "constant";
        if (mode is not "constant")
        {
            throw context.Unsupported(expression, "TorchSharp Pad scanning currently supports constant padding only.");
        }
        var padsName = $"__{context.Outputs[0].Name}_pads";
        StaticInt64Vector.AddInitializer(
            context: context,
            name: padsName,
            values: pads
        );
        var node = new Onnxify.Pad(
            "pad",
            new Onnxify.PadInputOutputOptions
            {
                Data = new OnnxEdge(input.Name),
                Pads = new OnnxEdge(padsName),
                Mode = mode,
                Output = context.RequireSingleOutputEdge(this),
            }
        );
        context.AddOperation(this, node, expression.Span);
        return true;
    }
}
