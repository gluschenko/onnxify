using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::gather")]
internal sealed class GatherElementsOperator() : CompilerOperator<Onnxify.GatherElements>(CompilerOperatorIdentity.Onnx("GatherElements"))
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.gather")];
    public override IReadOnlyList<string> AttributeNames { get; } = ["axis"];
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 2;
    protected override string PrintTorchSharp(Onnxify.GatherElements node, CompilerSourceSpan? span)
    {
        var result = CompilerTorchSharpCall.Format(
            methodName: "torch.gather",
            arguments:
            [
                $"input: {CompilerCSharpNaming.Identifier(node.Data.Name)}",
                $"dim: {node.Axis ?? 0}L",
                $"index: {CompilerCSharpNaming.Identifier(node.Indices.Name)}",
            ]
        );

        return result;
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        if (context.CallName != "torch.gather" || context.Invocation is not { Arguments.Count: 3 } call)
        {
            return false;
        }
        var input = context.RequireTensorReference(call.Arguments[0], OnnxName);
        var axis = StaticInt64Vector.ReadScalar(call.Arguments[1], context, "gather axis");
        var indices = context.RequireTensorReference(call.Arguments[2], OnnxName);
        context.AddOperation(
            compilerOperator: this,
            inputs: [input, indices],
            attributes:
            [
                new CompilerAttribute(
                    "axis",
                    new CompilerSignedIntegerLiteral(CompilerElementType.Int64, axis)
                ),
            ],
            span: expression.Span
        );
        return true;
    }
}
