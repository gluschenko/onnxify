using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::index_put")]
internal sealed class ScatterNDOperator() : CompilerOperator<Onnxify.ScatterND>(CompilerOperatorIdentity.Onnx("ScatterND"))
{
    public override string? PrintTorchSharpHelper()
    {
        return """
            private static global::TorchSharp.torch.Tensor ScatterNdTensor(
                global::TorchSharp.torch.Tensor data,
                global::TorchSharp.torch.Tensor indices,
                global::TorchSharp.torch.Tensor updates,
                string reduction
            )
            {
                if (reduction != "none")
                {
                    throw new NotSupportedException($"ScatterND reduction '{reduction}' is unsupported.");
                }
                using var cpuIndices = indices.to(torch.ScalarType.Int64).cpu();
                var indexShape = cpuIndices.shape;
                if (indexShape.Length == 0)
                {
                    throw new InvalidOperationException("ScatterND indices must have rank at least one.");
                }
                var tupleLength = checked((int)indexShape[^1]);
                if (tupleLength <= 0 || tupleLength > data.shape.Length)
                {
                    throw new InvalidOperationException("ScatterND index tuple length is outside the data rank.");
                }
                var updateCount = indexShape.Aggregate(1L, static (count, dimension) => count * dimension) / tupleLength;
                var sliceSize = data.shape.Skip(tupleLength).Aggregate(1L, static (count, dimension) => count * dimension);
                var strides = new long[data.shape.Length];
                var stride = 1L;
                for (var axis = data.shape.Length - 1; axis >= 0; axis--)
                {
                    strides[axis] = stride;
                    stride *= data.shape[axis];
                }
                var rawIndices = cpuIndices.data<long>().ToArray();
                var offsets = new long[checked((int)(updateCount * sliceSize))];
                for (var update = 0L; update < updateCount; update++)
                {
                    var baseOffset = 0L;
                    for (var axis = 0; axis < tupleLength; axis++)
                    {
                        var indexOffset = checked((int)(update * tupleLength + axis));
                        var index = rawIndices[indexOffset];
                        if (index < 0)
                        {
                            index += data.shape[axis];
                        }
                        if (index < 0 || index >= data.shape[axis])
                        {
                            throw new IndexOutOfRangeException("ScatterND index is outside the corresponding dimension.");
                        }
                        baseOffset += index * strides[axis];
                    }
                    for (var offset = 0L; offset < sliceSize; offset++)
                    {
                        var targetOffset = checked((int)(update * sliceSize + offset));
                        offsets[targetOffset] = baseOffset + offset;
                    }
                }
                var result = data.clone();
                using var flatResult = result.reshape(-1);
                using var offsetTensor = torch.tensor(
                    dataArray: offsets,
                    dimensions: new long[] { offsets.LongLength },
                    dtype: torch.ScalarType.Int64,
                    device: data.device
                );
                using var flatUpdates = updates.reshape(-1).to(data.device);
                flatResult.scatter_(0L, offsetTensor, flatUpdates);
                return result;
            }
            """;
    }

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
    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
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
