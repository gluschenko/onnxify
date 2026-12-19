using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::topk")]
internal sealed class TopKOperator() : CompilerOperator<Onnxify.TopK>(CompilerOperatorIdentity.Onnx("TopK"))
{
    public override string? PrintTorchSharpHelper()
    {
        return """
            private static global::TorchSharp.torch.Tensor[] TopKTensor(
                global::TorchSharp.torch.Tensor input,
                global::TorchSharp.torch.Tensor k,
                long axis,
                bool largest,
                bool sorted
            )
            {
                var count = checked((int)k.data<long>().ToArray()[0]);
                var results = input.topk(
                    k: count,
                    dim: checked((int)axis),
                    largest: largest,
                    sorted: sorted
                );
                var result = new global::TorchSharp.torch.Tensor[] { results.values, results.indexes };
                return result;
            }
            """;
    }

    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call("torch.topk")];
    public override IReadOnlyList<string> AttributeNames { get; } = ["axis", "largest", "sorted"];
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 2;
    public override int MinimumOutputCount => 2;
    public override int MaximumOutputCount => 2;
    protected override string PrintTorchSharp(Onnxify.TopK node, CompilerSourceSpan? span)
    {
        if (node.K.Name.StartsWith("__", StringComparison.Ordinal))
        {
            throw Unsupported(span, "TopK requires a static int64 k initializer.");
        }
        var largest = ((node.Largest ?? 1) != 0).ToString().ToLowerInvariant();
        var sorted = ((node.Sorted ?? 1) != 0).ToString().ToLowerInvariant();
        var result = CompilerTorchSharpCall.Format(
            methodName: "TopKTensor",
            arguments:
            [
                $"input: {CompilerCSharpNaming.Identifier(node.X.Name)}",
                $"k: {CompilerCSharpNaming.Identifier(node.K.Name)}",
                $"axis: {node.Axis ?? -1}L",
                $"largest: {largest}",
                $"sorted: {sorted}",
            ]
        );

        return result;
    }

    protected override string PrintTorchSharp(
        Onnxify.TopK node,
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        var suffix = node.Outputs.Count > 1
            && node.Outputs.Skip(1).All(output => !context.IsValueUsed(output.Name))
                ? ".values"
                : string.Empty;
        var result = PrintTorchSharp(node, operation.Span) + suffix;

        return result;
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        if (context.CallName != "torch.topk" || context.Invocation is not { Arguments.Count: >= 2 and <= 5 } call)
        {
            return false;
        }
        var input = context.RequireTensorReference(call.Arguments[0], OnnxName);
        var k = StaticInt64Vector.ReadScalar(call.Arguments[1], context, "TopK k");
        var axis = call.Arguments.Count > 2
            ? StaticInt64Vector.ReadScalar(call.Arguments[2], context, "TopK axis")
            : -1;
        var largest = call.Arguments.Count <= 3 || call.Arguments[3] is not CompilerLiteralExpression { Literal: CompilerBooleanLiteral { Value: false } };
        var sorted = call.Arguments.Count <= 4 || call.Arguments[4] is not CompilerLiteralExpression { Literal: CompilerBooleanLiteral { Value: false } };
        var kName = $"__{context.Outputs[0].Name}_k";
        StaticInt64Vector.AddInitializer(
            context: context,
            name: kName,
            values: [k]
        );
        var node = new Onnxify.TopK(
            "topk",
            new Onnxify.TopKInputOutputOptions
            {
                X = new OnnxEdge(input.Name),
                K = new OnnxEdge(kName),
                Axis = axis,
                Largest = largest ? 1 : 0,
                Sorted = sorted ? 1 : 0,
                Values = new OnnxEdge(context.Outputs[0].Name),
                Indices = new OnnxEdge(context.Outputs[1].Name),
            }
        );
        context.AddOperation(this, node, expression.Span);
        return true;
    }
}
