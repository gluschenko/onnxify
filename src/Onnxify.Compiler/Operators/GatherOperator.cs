using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::embedding")]
internal sealed class GatherOperator() : CompilerOperator<Onnxify.Gather>(CompilerOperatorIdentity.Onnx("Gather"))
{
    public override bool TryRewriteTorchSharpModuleCall(
        CompilerTorchSharpChildModuleDescriptor childModule,
        string childName,
        InvocationExpressionSyntax invocation,
        out ExpressionSyntax? rewrittenExpression)
    {
        if (!childModule.TypeName.EndsWith(".Embedding", StringComparison.Ordinal)
            || invocation.ArgumentList.Arguments.Count < 1)
        {
            rewrittenExpression = null;
            return false;
        }

        var weight = SyntaxFactory.MemberAccessExpression(
            SyntaxKind.SimpleMemberAccessExpression,
            SyntaxFactory.IdentifierName(childName),
            SyntaxFactory.IdentifierName("weight"));
        var indexSelect = SyntaxFactory.MemberAccessExpression(
            SyntaxKind.SimpleMemberAccessExpression,
            weight,
            SyntaxFactory.IdentifierName("index_select"));
        var arguments = SyntaxFactory.SeparatedList(
        [
            SyntaxFactory.Argument(SyntaxFactory.LiteralExpression(
                SyntaxKind.NumericLiteralExpression,
                SyntaxFactory.Literal(0))),
            invocation.ArgumentList.Arguments[0],
        ]);
        rewrittenExpression = SyntaxFactory.InvocationExpression(
            indexSelect,
            SyntaxFactory.ArgumentList(arguments));
        return true;
    }

    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } =
    [CompilerTorchSharpForm.Call("Tensor.index_select")];
    public override IReadOnlyList<string> AttributeNames { get; } = ["axis"];
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 2;
    public override IReadOnlyList<CompilerElementType?> InputElementTypes { get; } = [null, CompilerElementType.Int64];
    protected override string PrintTorchSharp(Onnxify.Gather node, CompilerSourceSpan? span)
    {
        return $"Gather({CompilerCSharpNaming.Identifier(node.Data.Name)}, {CompilerCSharpNaming.Identifier(node.Indices.Name)}, {node.Axis ?? 0}L)";
    }

    public override string? PrintTorchSharpHelper()
    {
        return """
            private static global::TorchSharp.torch.Tensor Gather(global::TorchSharp.torch.Tensor data, global::TorchSharp.torch.Tensor indices, long axis)
            {
                var rank = data.shape.Length;
                if (axis < 0) axis += rank;
                if (axis < 0 || axis >= rank) throw new ArgumentOutOfRangeException(nameof(axis));
                var flatIndices = indices.reshape(-1L);
                var selected = data.index_select(axis, flatIndices);
                var outputShape = new long[data.shape.Length - 1 + indices.shape.Length];
                Array.Copy(data.shape, 0, outputShape, 0, (int)axis);
                Array.Copy(indices.shape, 0, outputShape, (int)axis, indices.shape.Length);
                Array.Copy(data.shape, (int)axis + 1, outputShape, (int)axis + indices.shape.Length, data.shape.Length - (int)axis - 1);
                return selected.reshape(outputShape);
            }
            """;
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        if (context.CallName != "Tensor.index_select" || context.Receiver is null || context.Invocation is not { Arguments.Count: 2 } invocation)
            return false;
        var axis = StaticInt64Vector.ReadScalar(invocation.Arguments[0], context, "Gather axis");
        var data = context.RequireTensorReference(context.Receiver, OnnxName);
        var indices = context.RequireTensorReference(invocation.Arguments[1], OnnxName);
        var output = context.RequireSingleOutputEdge(this);
        context.AddOperation(this, new Onnxify.Gather("gather", new Onnxify.GatherInputOutputOptions
        {
            Data = new OnnxEdge(data.Name),
            Indices = new OnnxEdge(indices.Name),
            Axis = axis,
            Output = output,
        }), expression.Span);
        return true;
    }
}
