using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::relu6")]
internal sealed class Relu6Operator() : TorchSharpCompositeOperator(
    "Relu6",
    "com.onnxify.compiler",
    "torch.nn.functional.relu6")
{
    private static readonly IReadOnlyCollection<CompilerElementType> SUPPORTED_INPUT_TYPES =
    [
        CompilerElementType.Float16,
        CompilerElementType.Float32,
        CompilerElementType.Float64,
        CompilerElementType.Int8,
        CompilerElementType.Int32,
    ];

    public override CompilerOperationCapability Capability => CompilerOperationCapability.Bidirectional;

    protected override IReadOnlyCollection<CompilerElementType> SupportedTensorInputTypes => SUPPORTED_INPUT_TYPES;

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var inputTypeError = ValidateKnownElementTypes(
            node.OpType,
            node.Inputs.Select(static input => input.Name),
            knownTypes,
            SUPPORTED_INPUT_TYPES,
            "the ONNX Runtime CPU Relu and Min kernels support Float16/32/64, Int8, and Int32 for this mapping.");
        return inputTypeError ?? ValidateOutputElementType(node, knownTypes);
    }

    public override bool TryScanOnnxSubgraph(
        CompilerOnnxSubgraphScanContext context,
        out CompilerOnnxStep? operation,
        out int consumedNodeCount)
    {
        operation = null;
        consumedNodeCount = 0;
        if (!context.TryGetNode<Onnxify.Relu>(0, out var relu)
            || !context.TryGetNode<OnnxNode>(1, out var castLike)
            || !context.TryGetNode<Onnxify.Min>(2, out var minimum)
            || relu is null || castLike is null || minimum is null
            || !IsDefaultCastLike(castLike)
            || !context.IsScalarConstant(castLike.Inputs[0].Name, 6d)
            || !string.Equals(castLike.Inputs[1].Name, relu.X.Name, StringComparison.Ordinal)
            || minimum.Data0.Count != 2
            || !minimum.Data0.Select(static input => input.Name).ToHashSet(StringComparer.Ordinal).SetEquals(
                [relu.Y.Name, castLike.Outputs[0].Name])
            || !context.CanCollapse(3))
        {
            return false;
        }

        operation = context.CreateCompositeStep(this, [relu.X.Name], minimum.OutputMin.Name, 3);
        consumedNodeCount = 3;
        return true;
    }

    public override void PrintOnnx(OnnxGraph graph, CompilerOnnxStep operation)
    {

        var input = Input(operation);
        var six = graph.AddTensor($"{operation.Name}__six", [], [6L]);
        var castSix = new OnnxEdge($"{operation.Name}__six_typed");
        graph.AddNode(new Onnxify.CastLike(
            name: $"{operation.Name}__cast_six",
            options: new CastLikeInputOutputOptions
            {
                Input = six,
                TargetType = input,
                Output = castSix,
            }));

        var relu = new OnnxEdge($"{operation.Name}__relu");
        graph.AddNode(new Onnxify.Relu(
            $"{operation.Name}__relu_node",
            new Onnxify.ReluInputOutputOptions { X = input, Y = relu }));
        graph.AddNode(new Onnxify.Min(
            operation.Name,
            new Onnxify.MinInputOutputOptions
            {
                Data0 = [relu, castSix],
                OutputMin = Output(operation),
            }));
    }

    private static bool IsDefaultCastLike(OnnxNode node) =>
        string.Equals(node.Domain, string.Empty, StringComparison.Ordinal)
        && string.Equals(node.OpType, "CastLike", StringComparison.Ordinal)
        && node.Inputs.Count == 2
        && node.Outputs.Count == 1
        && IsDefaultCastLikeNode(node);
}
