using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::sign")]
internal sealed class TorchSignOperator() : TorchSharpCompositeOperator(
    "Sign",
    "com.onnxify.compiler",
    "torch.sign",
    "Tensor.sign")
{
    private static readonly CompilerElementType[] SupportedTypes =
    [CompilerElementType.Float32, CompilerElementType.Float64];

    public override CompilerOperationCapability Capability => CompilerOperationCapability.Bidirectional;

    protected override IReadOnlyCollection<CompilerElementType> SupportedTensorInputTypes => SupportedTypes;

    public override string PrintTorchSharp(CompilerOnnxStep operation) =>
        $"{CompilerCSharpNaming.Identifier(operation.Node.Inputs[0].Name)}.sign()";

    public override string PrintTorchSharp(
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context) => PrintTorchSharp(operation);

    public override bool TryScanOnnxSubgraph(
        CompilerOnnxSubgraphScanContext context,
        out CompilerOnnxStep? operation,
        out int consumedNodeCount)
    {
        operation = null;
        consumedNodeCount = 0;

        if (!context.TryGetNode<Onnxify.IsNaN>(0, out var isNaN)
            || !context.TryGetNode<Onnxify.Sign>(1, out var sign)
            || isNaN is null
            || sign is null
            || !string.Equals(isNaN.X.Name, sign.Input.Name, StringComparison.Ordinal))
        {
            return false;
        }

        if (context.TryGetNode<Onnxify.Where>(2, out var where)
            && where is not null
            && string.Equals(where.Condition.Name, isNaN.Y.Name, StringComparison.Ordinal)
            && string.Equals(where.Y.Name, sign.Output.Name, StringComparison.Ordinal)
            && context.IsScalarConstant(where.X.Name, 0d)
            && context.CanCollapse(3))
        {
            operation = context.CreateCompositeStep(this, [sign.Input.Name], where.Output.Name, 3);
            consumedNodeCount = 3;
            return true;
        }

        if (context.TryGetNode<OnnxNode>(2, out var castLike)
            && castLike is not null
            && IsZeroCastLike(castLike, isNaN.X.Name)
            && context.IsScalarConstant(castLike.Inputs[0].Name, 0d)
            && context.TryGetNode<Onnxify.Where>(3, out where)
            && where is not null
            && string.Equals(where.Condition.Name, isNaN.Y.Name, StringComparison.Ordinal)
            && string.Equals(where.X.Name, castLike.Outputs[0].Name, StringComparison.Ordinal)
            && string.Equals(where.Y.Name, sign.Output.Name, StringComparison.Ordinal)
            && context.CanCollapse(4))
        {
            operation = context.CreateCompositeStep(this, [sign.Input.Name], where.Output.Name, 4);
            consumedNodeCount = 4;
            return true;
        }

        return false;
    }

    public override void PrintOnnx(OnnxGraph graph, CompilerOnnxStep operation)
    {
        var input = Input(operation);
        var isNaN = new OnnxEdge($"{operation.Name}__isnan");
        var sign = new OnnxEdge($"{operation.Name}__sign");
        var zero = AddFloatInitializer(graph, operation, "zero", 0d);
        graph.AddNode(new Onnxify.IsNaN(
            $"{operation.Name}__isnan_node",
            new Onnxify.IsNaNInputOutputOptions { X = input, Y = isNaN }));
        graph.AddNode(new Onnxify.Sign(
            $"{operation.Name}__sign_node",
            new Onnxify.SignInputOutputOptions { Input = input, Output = sign }));
        graph.AddNode(new Onnxify.Where(
            operation.Name,
            new Onnxify.WhereInputOutputOptions { Condition = isNaN, X = zero, Y = sign, Output = Output(operation) }));
    }

    private static bool IsZeroCastLike(OnnxNode node, string inputName) =>
        string.Equals(node.Domain, string.Empty, StringComparison.Ordinal)
        && string.Equals(node.OpType, "CastLike", StringComparison.Ordinal)
        && node.Inputs.Count == 2
        && node.Outputs.Count == 1
        && string.Equals(node.Inputs[1].Name, inputName, StringComparison.Ordinal)
        && node.Attributes.All(static attribute =>
            string.Equals(attribute.Name, "saturate", StringComparison.Ordinal)
            && attribute.GetValue() is long value
            && value == 1);
}
