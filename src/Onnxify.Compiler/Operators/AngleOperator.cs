using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::angle")]
internal sealed class AngleOperator() : TorchSharpCompositeOperator("Angle", "com.onnxify.compiler", "torch.angle")
{
    public override CompilerOperationCapability Capability => CompilerOperationCapability.Bidirectional;
    protected override IReadOnlyCollection<CompilerElementType> SupportedTensorInputTypes =>
    [CompilerElementType.Float32, CompilerElementType.Float64];

    public override bool TryScanOnnxSubgraph(
        CompilerOnnxSubgraphScanContext context,
        out CompilerOnnxStep? operation,
        out int consumedNodeCount)
    {
        operation = null;
        consumedNodeCount = 0;
        if (!context.TryGetNode<Onnxify.Less>(0, out var less)
            || !context.TryGetNode<Onnxify.Where>(1, out var finiteAngle)
            || !context.TryGetNode<Onnxify.IsNaN>(2, out var isNaN)
            || !context.TryGetNode<Onnxify.Where>(3, out var where)
            || less is null || finiteAngle is null || isNaN is null || where is null
            || !context.IsScalarConstant(less.B.Name, 0d)
            || !(context.IsScalarConstant(finiteAngle.X.Name, Math.PI)
                || context.IsScalarConstant(finiteAngle.X.Name, (double)(float)Math.PI))
            || !string.Equals(less.C.Name, finiteAngle.Condition.Name, StringComparison.Ordinal)
            || !string.Equals(less.B.Name, finiteAngle.Y.Name, StringComparison.Ordinal)
            || !string.Equals(less.A.Name, isNaN.X.Name, StringComparison.Ordinal)
            || !string.Equals(finiteAngle.Output.Name, where.Y.Name, StringComparison.Ordinal)
            || !string.Equals(isNaN.Y.Name, where.Condition.Name, StringComparison.Ordinal)
            || !string.Equals(isNaN.X.Name, where.X.Name, StringComparison.Ordinal)
            || !context.CanCollapse(4))
        {
            return false;
        }

        operation = context.CreateCompositeStep(this, [less.A.Name], where.Output.Name, 4);
        consumedNodeCount = 4;
        return true;
    }

    public override void PrintOnnx(OnnxGraph graph, CompilerOnnxStep operation)
    {

        var zero = AddFloatInitializer(graph, operation, "zero", 0d);
        var pi = AddFloatInitializer(graph, operation, "pi", Math.PI);
        var negative = new OnnxEdge($"{operation.Name}__negative");
        graph.AddNode(new Onnxify.Less($"{operation.Name}__less", new Onnxify.LessInputOutputOptions
        {
            A = Input(operation), B = zero, C = negative,
        }));
        graph.AddNode(new Onnxify.Where($"{operation.Name}__where", new Onnxify.WhereInputOutputOptions
        {
            Condition = negative, X = pi, Y = zero, Output = new OnnxEdge($"{operation.Name}__finite_angle"),
        }));
        var isNaN = new OnnxEdge($"{operation.Name}__is_nan");
        graph.AddNode(new Onnxify.IsNaN($"{operation.Name}__is_nan_node", new Onnxify.IsNaNInputOutputOptions
        {
            X = Input(operation), Y = isNaN,
        }));
        graph.AddNode(new Onnxify.Where($"{operation.Name}__preserve_nan", new Onnxify.WhereInputOutputOptions
        {
            Condition = isNaN,
            X = Input(operation),
            Y = new OnnxEdge($"{operation.Name}__finite_angle"),
            Output = Output(operation),
        }));
    }
}
