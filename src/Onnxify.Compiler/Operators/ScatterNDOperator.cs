using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::index_put")]
internal sealed class ScatterNDOperator() : CompilerOperator<Onnxify.ScatterND>(CompilerOperatorIdentity.Onnx("ScatterND"))
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.scatter_nd")];
    public override IReadOnlyList<string> AttributeNames { get; } = ["reduction"];
    public override int MinimumInputCount => 3;
    public override int MaximumInputCount => 3;
    protected override string PrintTorchSharp(Onnxify.ScatterND node, CompilerSourceSpan? span)
    {
        if (node.Reduction is not (null or "none"))
        {
            throw Unsupported(span, "ScatterND supports reduction='none' only.");
        }

        var result = CompilerTorchSharpCall.Format(
            methodName: "ScatterNdTensor",
            arguments:
            [
                $"data: {CompilerCSharpNaming.Identifier(node.Data.Name)}",
                $"indices: {CompilerCSharpNaming.Identifier(node.Indices.Name)}",
                $"updates: {CompilerCSharpNaming.Identifier(node.Updates.Name)}",
                $"reduction: \"{node.Reduction ?? "none"}\"",
            ]
        );

        return result;
    }
    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (context.CallName != "torch.scatter_nd" || context.Invocation is not { Arguments.Count: 3 } call)
        {
            return false;
        }
        var data = context.RequireTensorReference(call.Arguments[0], OnnxName);
        var indices = context.RequireTensorReference(call.Arguments[1], OnnxName);
        var updates = context.RequireTensorReference(call.Arguments[2], OnnxName);
        var node = new Onnxify.ScatterND(
            "scatter_nd",
            new Onnxify.ScatterNDInputOutputOptions
            {
                Data = new OnnxEdge(data.Name),
                Indices = new OnnxEdge(indices.Name),
                Updates = new OnnxEdge(updates.Name),
                Output = context.RequireSingleOutputEdge(this),
            }
        );
        context.AddOperation(this, node, expression.Span);
        return true;
    }
}
