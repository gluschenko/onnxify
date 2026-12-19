using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::floor_divide")]
[CompilerTorchOperator("_operator::floordiv")]
internal sealed class FloorDivideOperator() : TorchSharpCompositeOperator("FloorDivide", "com.onnxify.compiler", "torch.floor_divide")
{
    protected override IReadOnlyCollection<CompilerElementType> SupportedTensorInputTypes =>
    [
        CompilerElementType.Float32, CompilerElementType.Float64,
        CompilerElementType.Int8, CompilerElementType.Int16, CompilerElementType.Int32, CompilerElementType.Int64,
        CompilerElementType.UInt8, CompilerElementType.UInt16, CompilerElementType.UInt32, CompilerElementType.UInt64,
    ];

    public override CompilerOperationCapability Capability => CompilerOperationCapability.Bidirectional;
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 2;
    public override bool SupportsMultidirectionalBroadcast => true;

    public override string PrintTorchSharp(CompilerOnnxStep operation)
    {
        return $"torch.floor_divide({CompilerCSharpNaming.Identifier(operation.Node.Inputs[0].Name)}, {CompilerCSharpNaming.Identifier(operation.Node.Inputs[1].Name)})";
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        var operands = (context.Receiver is null
                ? Array.Empty<CompilerExpression>()
                : [context.Receiver])
            .Concat(context.Invocation?.Arguments ?? Array.Empty<CompilerExpression>())
            .ToArray();
        if (operands.Length != 2
            || !context.TryGetTensorElementType(operands[0], out var leftType)
            || !context.TryGetTensorElementType(operands[1], out var rightType))
        {
            throw context.Unsupported(expression, "TorchSharp floor_divide export requires statically known tensor element types.");
        }

        if (leftType != rightType)
        {
            throw context.Unsupported(expression, $"TorchSharp floor_divide requires matching tensor element types; found '{leftType}' and '{rightType}'.");
        }

        if (!SupportedTensorInputTypes.Contains(leftType))
        {
            throw context.Unsupported(expression, $"TorchSharp floor_divide does not support tensor element type '{leftType}'.");
        }

        return base.TryScanTorchSharp(context, expression);
    }

    public override void PrintOnnx(OnnxGraph graph, CompilerOnnxStep operation)
    {
        if (operation.Node.Inputs.Count != 2 || operation.Node.Outputs.Count != 1
            || !TryGetElementType(graph, operation.Node.Inputs[0].Name, out var systemElementType))
        {
            throw Unsupported(operation.Span, "FloorDivide ONNX emission requires two typed tensor inputs and one output.");
        }

        var elementType = CompilerElementTypeMap.FromSystemType(systemElementType!);
        AddOnnxNodes(
            graph,
            operation.Name,
            operation.Node.Inputs[0].Name,
            operation.Node.Inputs[1].Name,
            operation.Node.Outputs[0].Name,
            elementType,
            operation.Span);
    }

    internal static void AddOnnxNodes(
        OnnxGraph graph,
        string name,
        string left,
        string right,
        string output,
        CompilerElementType elementType,
        CompilerSourceSpan? span = null,
        Func<string, string>? allocateName = null)
    {
        var nodeSequence = 0;
        if (elementType is CompilerElementType.Float32 or CompilerElementType.Float64)
        {
            Add("Div", [left, right], Name("div"));
            Add("Floor", [Name("div")], output);
            return;
        }

        if (elementType is CompilerElementType.UInt8 or CompilerElementType.UInt16
            or CompilerElementType.UInt32 or CompilerElementType.UInt64)
        {
            Add("Div", [left, right], output);
            return;
        }

        if (elementType is not (CompilerElementType.Int8 or CompilerElementType.Int16
            or CompilerElementType.Int32 or CompilerElementType.Int64))
        {
            throw Unsupported(span, $"FloorDivide does not support tensor element type '{elementType}'.");
        }

        var signLeft = Name("sign_left");
        var signRight = Name("sign_right");
        var equalSigns = Name("equal_signs");
        var differentSigns = Name("different_signs");
        var remainder = Name("remainder");
        var remainderNonZero = Name("remainder_nonzero");
        var correctionCondition = Name("correction_condition");
        var correction = Name("correction");
        var quotient = Name("quotient");
        Add("Sign", [left], signLeft);
        Add("Sign", [right], signRight);
        Add("Equal", [signLeft, signRight], equalSigns);
        Add("Not", [equalSigns], differentSigns);
        Add("Mod", [left, right], remainder);
        Add("Cast", [remainder], remainderNonZero, [new CompilerAttribute("to", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, 9))]);
        Add("And", [differentSigns, remainderNonZero], correctionCondition);
        Add("Cast", [correctionCondition], correction, [new CompilerAttribute("to", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, GetOnnxElementTypeCode(elementType)))]);
        Add("Div", [left, right], quotient);
        Add("Sub", [quotient, correction], output);
        return;

        string Name(string suffix) => allocateName?.Invoke(suffix) ?? $"{name}__floor_divide_{suffix}";

        void Add(string operatorName, IReadOnlyList<string> inputs, string outputName, IReadOnlyList<CompilerAttribute>? attributes = null)
        {
            if (!CompilerOperatorRegistry.TryGetOnnx(string.Empty, operatorName, out var compilerOperator)
                || compilerOperator is null)
            {
                throw Unsupported(span, $"FloorDivide lowering requires the typed ONNX '{operatorName}' operator mapping.");
            }

            var node = compilerOperator.CreateNode(
                Name($"{operatorName.ToLowerInvariant()}_node_{nodeSequence++}"),
                inputs.Select(static input => new CompilerValueReference(input)),
                [new CompilerValueReference(outputName)],
                attributes,
                span);
            graph.AddNode(node.Node);
        }
    }

    private static long GetOnnxElementTypeCode(CompilerElementType elementType) => elementType switch
    {
        CompilerElementType.Int8 => 3,
        CompilerElementType.Int16 => 5,
        CompilerElementType.Int32 => 6,
        CompilerElementType.Int64 => 7,
        _ => throw new System.ArgumentOutOfRangeException(nameof(elementType)),
    };

    public override bool TryScanOnnxSubgraph(
        CompilerOnnxSubgraphScanContext context,
        out CompilerOnnxStep? operation,
        out int consumedNodeCount)
    {
        operation = null;
        consumedNodeCount = 0;

        if (TryScanSignedIntegerPattern(context, out operation, out consumedNodeCount))
        {
            return true;
        }

        if (context.TryGetNode<Onnxify.Div>(0, out var divide)
            && divide is not null
            && TryGetElementType(context.Graph, divide.A.Name, out var elementType))
        {
            if (elementType == typeof(float) || elementType == typeof(double))
            {
                if (context.TryGetNode<Onnxify.Floor>(1, out var floor)
                    && floor is not null
                    && string.Equals(divide.C.Name, floor.X.Name, StringComparison.Ordinal)
                    && context.CanCollapse(2))
                {
                    operation = context.CreateCompositeStep(this, [divide.A.Name, divide.B.Name], floor.Y.Name, 2);
                    consumedNodeCount = 2;
                    return true;
                }
            }
            else if (elementType == typeof(byte)
                || elementType == typeof(ushort)
                || elementType == typeof(uint)
                || elementType == typeof(ulong))
            {
                operation = context.CreateCompositeStep(this, [divide.A.Name, divide.B.Name], divide.C.Name, 1);
                consumedNodeCount = 1;
                return true;
            }
        }

        return false;
    }

    private bool TryScanSignedIntegerPattern(
        CompilerOnnxSubgraphScanContext context,
        out CompilerOnnxStep? operation,
        out int consumedNodeCount)
    {
        operation = null;
        consumedNodeCount = 0;
        if (!context.TryGetNode<Onnxify.Sign>(0, out var signA)
            || !context.TryGetNode<Onnxify.Sign>(1, out var signB)
            || !context.TryGetNode<Onnxify.Equal>(2, out var equalSigns)
            || !context.TryGetNode<Onnxify.Not>(3, out var differentSigns)
            || !context.TryGetNode<Onnxify.Mod>(4, out var modulo)
            || !context.TryGetNode<Onnxify.Cast>(5, out var remainderIsNonZero)
            || !context.TryGetNode<Onnxify.And>(6, out var correctionCondition)
            || !context.TryGetNode<Onnxify.Cast>(7, out var correction)
            || !context.TryGetNode<Onnxify.Div>(8, out var divide)
            || !context.TryGetNode<Onnxify.Sub>(9, out var subtract)
            || signA is null || signB is null || equalSigns is null || differentSigns is null
            || modulo is null || remainderIsNonZero is null || correctionCondition is null || correction is null
            || divide is null || subtract is null
            || modulo.Fmod is not (null or 0)
            || remainderIsNonZero.To != 9
            || correction.To != GetTensorElementTypeCode(context.Graph, modulo.A.Name)
            || !string.Equals(signB.Input.Name, modulo.B.Name, StringComparison.Ordinal)
            || !string.Equals(signA.Input.Name, modulo.A.Name, StringComparison.Ordinal)
            || !string.Equals(signA.Output.Name, equalSigns.A.Name, StringComparison.Ordinal)
            || !string.Equals(signB.Output.Name, equalSigns.B.Name, StringComparison.Ordinal)
            || !string.Equals(equalSigns.C.Name, differentSigns.Inputs[0].Name, StringComparison.Ordinal)
            || !string.Equals(differentSigns.Outputs[0].Name, correctionCondition.A.Name, StringComparison.Ordinal)
            || !string.Equals(modulo.C.Name, remainderIsNonZero.Input.Name, StringComparison.Ordinal)
            || !string.Equals(remainderIsNonZero.Output.Name, correctionCondition.B.Name, StringComparison.Ordinal)
            || !string.Equals(correctionCondition.C.Name, correction.Input.Name, StringComparison.Ordinal)
            || !string.Equals(signA.Input.Name, divide.A.Name, StringComparison.Ordinal)
            || !string.Equals(signB.Input.Name, divide.B.Name, StringComparison.Ordinal)
            || !string.Equals(divide.C.Name, subtract.A.Name, StringComparison.Ordinal)
            || !string.Equals(correction.Output.Name, subtract.B.Name, StringComparison.Ordinal)
            || !context.CanCollapse(10))
        {
            return false;
        }

        operation = context.CreateCompositeStep(this, [divide.A.Name, divide.B.Name], subtract.C.Name, 10);
        consumedNodeCount = 10;
        return true;
    }

    private static bool TryGetElementType(OnnxGraph graph, string name, out Type? elementType)
    {
        elementType = graph.GetValue(name) switch
        {
            OnnxValue { Type: OnnxTensorType tensorType } => tensorType.Type,
            OnnxTensor tensor => tensor.DataType,
            _ => null,
        };
        return elementType is not null;
    }

    private static long GetTensorElementTypeCode(OnnxGraph graph, string name)
    {
        if (!TryGetElementType(graph, name, out var type))
        {
            return -1;
        }

        return type == typeof(float) ? 1
            : type == typeof(byte) ? 2
            : type == typeof(sbyte) ? 3
            : type == typeof(ushort) ? 4
            : type == typeof(short) ? 5
            : type == typeof(int) ? 6
            : type == typeof(long) ? 7
            : type == typeof(bool) ? 9
            : type == typeof(double) ? 11
            : type == typeof(uint) ? 12
            : type == typeof(ulong) ? 13
            : -1;
    }
}
