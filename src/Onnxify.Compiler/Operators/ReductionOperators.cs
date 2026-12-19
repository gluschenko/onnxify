using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::amax")]
[CompilerTorchOperator("aten::max.dim")]
internal sealed class ReduceMaxOperator() : ReductionOperator<Onnxify.ReduceMax>("ReduceMax", "torch.amax") { }

[CompilerTorchOperator("aten::mean.dim")]
internal sealed class ReduceMeanOperator() : ReductionOperator<Onnxify.ReduceMean>("ReduceMean", "torch.mean") { }

internal abstract class ReductionOperator<TNode>(string name, string torchName) : CompilerOperator<TNode>(CompilerOperatorIdentity.Onnx(name))
    where TNode : OnnxNode
{
    public override string? PrintTorchSharpHelper()
    {
        return """
            private static global::TorchSharp.torch.Tensor ReduceMaxTensor(
                global::TorchSharp.torch.Tensor input,
                global::TorchSharp.torch.Tensor axes,
                bool keepDims,
                bool noopWithEmptyAxes
            )
            {
                return ReduceMaxTensor(
                    input: input,
                    axes: axes.data<long>().ToArray(),
                    keepDims: keepDims,
                    noopWithEmptyAxes: noopWithEmptyAxes
                );
            }

            private static global::TorchSharp.torch.Tensor ReduceMaxTensor(
                global::TorchSharp.torch.Tensor input,
                long[]? axes,
                bool keepDims,
                bool noopWithEmptyAxes
            )
            {
                if (noopWithEmptyAxes && axes is { Length: 0 })
                {
                    return input;
                }
                var reducedAxes = axes is null || axes.Length == 0
                    ? Enumerable.Range(0, input.shape.Length)
                        .Select(static axis => (long)axis)
                        .ToArray()
                    : axes.Select(axis => axis < 0 ? axis + input.shape.Length : axis)
                        .ToArray();
                var result = input;
                foreach (var axis in reducedAxes.OrderByDescending(static axis => axis))
                {
                    result = result.max(axis, keepdim: keepDims).values;
                }
                return result;
            }

            private static global::TorchSharp.torch.Tensor ReduceMeanTensor(
                global::TorchSharp.torch.Tensor input,
                global::TorchSharp.torch.Tensor axes,
                bool keepDims,
                bool noopWithEmptyAxes
            )
            {
                return ReduceMeanTensor(
                    input: input,
                    axes: axes.data<long>().ToArray(),
                    keepDims: keepDims,
                    noopWithEmptyAxes: noopWithEmptyAxes
                );
            }

            private static global::TorchSharp.torch.Tensor ReduceMeanTensor(
                global::TorchSharp.torch.Tensor input,
                long[]? axes,
                bool keepDims,
                bool noopWithEmptyAxes
            )
            {
                if (noopWithEmptyAxes && axes is { Length: 0 })
                {
                    return input;
                }
                var reducedAxes = axes is null || axes.Length == 0
                    ? Enumerable.Range(0, input.shape.Length)
                        .Select(static axis => (long)axis)
                        .ToArray()
                    : axes.Select(axis => axis < 0 ? axis + input.shape.Length : axis)
                        .ToArray();
                var result = input;
                foreach (var axis in reducedAxes.OrderByDescending(static axis => axis))
                {
                    result = result.mean(new long[] { axis }, keepdim: keepDims);
                }
                return result;
            }
            """;
    }

    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call(torchName)];
    public override int MinimumInputCount => 1;
    public override int MaximumInputCount => 2;
    public override IReadOnlyList<string> AttributeNames { get; } = ["axes", "keepdims", "noop_with_empty_axes"];
    protected override bool AllowsEmptyOptionalInputs => true;

    protected override string PrintTorchSharp(TNode genericNode, CompilerSourceSpan? span)
    {
        var node = (OnnxNode)genericNode;
        var input = CompilerCSharpNaming.Identifier(node.Inputs[0].Name);
        var keep = ReadInt(node, "keepdims", 1) != 0;
        var axes = ReadLongs(node, "axes");
        var noop = ReadInt(node, "noop_with_empty_axes", 0) != 0;
        var axesExpression = node.Inputs.Count > 1 && !string.IsNullOrEmpty(node.Inputs[1].Name)
            ? CompilerCSharpNaming.Identifier(node.Inputs[1].Name)
            : $"new long[] {{ {string.Join(", ", axes)} }}";
        var result = CompilerTorchSharpCall.Format(
            methodName: $"{OnnxName}Tensor",
            arguments:
            [
                $"input: {input}",
                $"axes: {axesExpression}",
                $"keepDims: {keep.ToString().ToLowerInvariant()}",
                $"noopWithEmptyAxes: {noop.ToString().ToLowerInvariant()}",
            ]
        );

        return result;
    }

    protected override string PrintTorchSharp(
        TNode _,
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        // Keep the imported form because typed projection may normalize legacy axes attributes.
        if (operation.Node.Inputs.Count < 2 || string.IsNullOrEmpty(operation.Node.Inputs[1].Name))
        {
            var node = operation.Node;
            var attributeAxes = ReadLongs(node, "axes");
            var keepDimensions = ReadInt(node, "keepdims", 1) != 0;
            var noOpOnEmptyAxes = ReadInt(node, "noop_with_empty_axes", 0) != 0;
            var operationResult = CompilerTorchSharpCall.Format(
                methodName: $"{OnnxName}Tensor",
                arguments:
                [
                    $"input: {CompilerCSharpNaming.Identifier(node.Inputs[0].Name)}",
                    $"axes: new long[] {{ {string.Join(", ", attributeAxes)} }}",
                    $"keepDims: {keepDimensions.ToString().ToLowerInvariant()}",
                    $"noopWithEmptyAxes: {noOpOnEmptyAxes.ToString().ToLowerInvariant()}",
                ]
            );

            return operationResult;
        }

        if (!context.TryGetTensorInitializer(operation.Node.Inputs[1].Name, out var axesInitializer)
            || axesInitializer is not { ElementType: CompilerElementType.Int64 }
            || axesInitializer.Values.Any(static value => value is not CompilerSignedIntegerLiteral))
            throw Unsupported(operation.Span, $"{OnnxName} axes must be a static int64 initializer.");
        var axes = axesInitializer.Values.Cast<CompilerSignedIntegerLiteral>().Select(static value => value.Value).ToArray();
        var keep = ReadInt(operation.Node, "keepdims", 1) != 0;
        var noop = ReadInt(operation.Node, "noop_with_empty_axes", 0) != 0;
        var result = CompilerTorchSharpCall.Format(
            methodName: $"{OnnxName}Tensor",
            arguments:
            [
                $"input: {CompilerCSharpNaming.Identifier(operation.Node.Inputs[0].Name)}",
                $"axes: new long[] {{ {string.Join(", ", axes)} }}",
                $"keepDims: {keep.ToString().ToLowerInvariant()}",
                $"noopWithEmptyAxes: {noop.ToString().ToLowerInvariant()}",
            ]
        );

        return result;
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        if (context.CallName != torchName || context.Invocation is not { Arguments.Count: >= 1 and <= 3 } call)
        {
            return false;
        }
        var input = context.RequireTensorReference(call.Arguments[0], OnnxName);
        long[] axes = [];
        if (call.Arguments.Count > 1)
        {
            axes = call.Arguments[1] is CompilerArrayExpression
                ? StaticInt64Vector.ReadVector(call.Arguments[1], context, $"{OnnxName} axes")
                : [StaticInt64Vector.ReadScalar(call.Arguments[1], context, $"{OnnxName} axis")];
        }
        var keep = call.Arguments.Count > 2 && call.Arguments[2] is CompilerLiteralExpression { Literal: CompilerBooleanLiteral { Value: true } };
        var axesName = $"__{context.Outputs[0].Name}_axes";
        StaticInt64Vector.AddInitializer(context, axesName, axes);
        context.AddOperation(
            compilerOperator: this,
            inputs: [input, new CompilerValueReference(axesName)],
            attributes:
            [
                new CompilerAttribute(
                    "keepdims",
                    new CompilerSignedIntegerLiteral(CompilerElementType.Int64, keep ? 1 : 0)
                ),
            ],
            span: expression.Span
        );
        return true;
    }

    private static long ReadInt(OnnxNode node, string key, long fallback) => node.Attributes.FirstOrDefault(a => a.Name == key)?.GetValue() is long value ? value : fallback;
    private static long[] ReadLongs(OnnxNode node, string key) => node.Attributes.FirstOrDefault(a => a.Name == key)?.GetValue() switch
    {
        long[] values => values,
        int[] values => values
            .Select(static value => (long)value)
            .ToArray(),
        _ => []
    };
}
