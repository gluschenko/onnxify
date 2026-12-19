using System.Globalization;
using Onnxify;

namespace Onnxify.Compiler.Operators;

internal abstract class BitwiseShiftCompositeOperator(string name, string methodName)
    : TorchSharpCompositeOperator(name, "com.onnxify.compiler", $"torch.{methodName}")
{
    private static readonly IReadOnlyCollection<CompilerElementType> SUPPORTED_SIGNED_TYPES =
    [
        CompilerElementType.Int8,
        CompilerElementType.Int32,
        CompilerElementType.Int64,
    ];

    protected string MethodName { get; } = methodName;
    public override CompilerOperationCapability Capability => CompilerOperationCapability.ImportOnly;
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 2;
    public override bool SupportsMultidirectionalBroadcast => true;

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var inputError = ValidateKnownInputElementTypes(
            node,
            knownTypes,
            SUPPORTED_SIGNED_TYPES,
            "TorchLib signed bitwise shift patterns execute through ONNX Runtime CPU UInt8/UInt32/UInt64 BitShift kernels.");
        if (inputError is not null)
        {
            return inputError;
        }

        if (node.Inputs.Count >= 1
            && node.Outputs.Count >= 1
            && knownTypes.TryGetValue(node.Inputs[0].Name, out var inputType)
            && inputType is CompilerTensorType inputTensorType
            && knownTypes.TryGetValue(node.Outputs[0].Name, out var outputType)
            && outputType is CompilerTensorType outputTensorType
            && inputTensorType.ElementType != outputTensorType.ElementType)
        {
            return $"{OnnxName} output element type must match its left input element type.";
        }

        return null;
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        throw context.Unsupported(
            expression,
            $"TorchSharp {MethodName} export is not enabled because ONNXScript specializes its signed lowering by runtime integer width.");
    }

    public override void PrintOnnx(OnnxGraph graph, CompilerOnnxStep operation)
    {

        throw Unsupported(operation.Span, $"{OnnxName} is import-only; its ONNXScript decomposition is width-specific.");
    }

    protected static bool TryResolveWidth(OnnxGraph graph, string inputName, out CompilerElementType signedType, out long signedCode, out long unsignedCode)
    {
        signedType = graph.GetValue(inputName) switch
        {
            OnnxValue { Type: OnnxTensorType tensorType } => CompilerElementTypeMap.FromSystemType(tensorType.Type),
            OnnxTensor tensor => CompilerElementTypeMap.FromSystemType(tensor.DataType),
            _ => CompilerElementType.Unknown,
        };

        (signedCode, unsignedCode) = signedType switch
        {
            CompilerElementType.Int8 => (3L, 2L),
            CompilerElementType.Int32 => (6L, 12L),
            CompilerElementType.Int64 => (7L, 13L),
            _ => (0L, 0L),
        };
        return signedCode != 0;
    }

    protected static bool IsDefaultCast(Onnxify.Cast node, long targetType)
    {
        return node.To == targetType
            && node.RoundMode is null or "up"
            && node.Saturate is null or 1;
    }

    protected static bool TryGetBitShift(
        CompilerOnnxSubgraphScanContext context,
        int relativeIndex,
        string expectedDirection,
        out OnnxNode? node)
    {
        node = null;
        if (!context.TryGetNode<OnnxNode>(relativeIndex, out var candidate)
            || candidate is null
            || !string.Equals(candidate.OpType, "BitShift", StringComparison.Ordinal)
            || candidate.Inputs.Count != 2
            || candidate.Outputs.Count != 1)
        {
            return false;
        }

        var direction = GetStringAttribute(candidate, "direction");
        if (!string.Equals(direction, expectedDirection, StringComparison.Ordinal))
        {
            return false;
        }

        node = candidate;
        return true;
    }

    protected static bool TryGetGenericNode(
        CompilerOnnxSubgraphScanContext context,
        int relativeIndex,
        string expectedOpType,
        int inputCount,
        out OnnxNode? node)
    {
        node = null;
        if (!context.TryGetNode<OnnxNode>(relativeIndex, out var candidate)
            || candidate is null
            || !string.Equals(candidate.OpType, expectedOpType, StringComparison.Ordinal)
            || candidate.Inputs.Count != inputCount
            || candidate.Outputs.Count != 1)
        {
            return false;
        }

        node = candidate;
        return true;
    }

    protected static bool IsScalarUnsignedConstant(OnnxGraph graph, string name, ulong expectedValue)
    {
        if (graph.GetValue(name) is not OnnxTensor tensor
            || tensor.Shape.Length != 0
            || tensor.Values.Count != 1
            || tensor.Values[0] is not IConvertible value)
        {
            return false;
        }

        try
        {
            return value.ToUInt64(CultureInfo.InvariantCulture) == expectedValue;
        }
        catch (Exception)
        {
            return false;
        }
    }

    private static string? GetStringAttribute(OnnxNode node, string name)
    {
        return node.Attributes
            .SingleOrDefault(attribute => string.Equals(attribute.Name, name, StringComparison.Ordinal))?
            .GetValue() as string;
    }
}

[CompilerTorchOperator("aten::bitwise_left_shift.Tensor")]
[CompilerTorchOperator("aten::bitwise_left_shift.Tensor_Scalar")]
[CompilerTorchOperator("aten::bitwise_left_shift.Scalar_Tensor")]
[CompilerTorchOperator("aten::__lshift__.Scalar")]
[CompilerTorchOperator("_operator::__lshift__")]
internal sealed class BitwiseLeftShiftCompositeOperator()
    : BitwiseShiftCompositeOperator("BitwiseLeftShift", "bitwise_left_shift")
{
    public override bool TryScanOnnxSubgraph(
        CompilerOnnxSubgraphScanContext context,
        out CompilerOnnxStep? operation,
        out int consumedNodeCount)
    {
        operation = null;
        consumedNodeCount = 0;
        if (!context.TryGetNode<Onnxify.Cast>(0, out var leftCast)
            || !context.TryGetNode<Onnxify.Cast>(1, out var rightCast)
            || !TryGetBitShift(context, 2, "LEFT", out var bitShift)
            || !context.TryGetNode<Onnxify.Cast>(3, out var outputCast)
            || leftCast is null || rightCast is null || bitShift is null || outputCast is null
            || !TryResolveWidth(context.Graph, leftCast.Input.Name, out var signedType, out var signedCode, out var unsignedCode)
            || !TryResolveWidth(context.Graph, rightCast.Input.Name, out var rightType, out _, out var rightUnsignedCode)
            || rightType != signedType || rightUnsignedCode != unsignedCode
            || !IsDefaultCast(leftCast, unsignedCode)
            || !IsDefaultCast(rightCast, unsignedCode)
            || !IsDefaultCast(outputCast, signedCode)
            || !string.Equals(leftCast.Output.Name, bitShift.Inputs[0].Name, StringComparison.Ordinal)
            || !string.Equals(rightCast.Output.Name, bitShift.Inputs[1].Name, StringComparison.Ordinal)
            || !string.Equals(bitShift.Outputs[0].Name, outputCast.Input.Name, StringComparison.Ordinal)
            || !context.CanCollapse(4))
        {
            return false;
        }

        operation = context.CreateCompositeStep(
            this,
            [leftCast.Input.Name, rightCast.Input.Name],
            outputCast.Output.Name,
            4);
        consumedNodeCount = 4;
        return true;
    }
}

[CompilerTorchOperator("aten::bitwise_right_shift.Tensor")]
[CompilerTorchOperator("aten::bitwise_right_shift.Tensor_Scalar")]
[CompilerTorchOperator("aten::bitwise_right_shift.Scalar_Tensor")]
[CompilerTorchOperator("aten::__rshift__.Scalar")]
[CompilerTorchOperator("_operator::__rshift__")]
internal sealed class BitwiseRightShiftCompositeOperator()
    : BitwiseShiftCompositeOperator("BitwiseRightShift", "bitwise_right_shift")
{
    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        if (node.Inputs.Count > 0
            && knownTypes.TryGetValue(node.Inputs[0].Name, out var inputType)
            && inputType is CompilerTensorType tensorType
            && tensorType.ElementType == CompilerElementType.Int8)
        {
            return "TorchLib Int8 arithmetic right shift uses ONNX Where, which has no Int8 CPU kernel in this ONNX Runtime build.";
        }

        return base.ValidateOnnxNode(node, knownTypes);
    }

    public override bool TryScanOnnxSubgraph(
        CompilerOnnxSubgraphScanContext context,
        out CompilerOnnxStep? operation,
        out int consumedNodeCount)
    {
        operation = null;
        consumedNodeCount = 0;
        if (!context.TryGetNode<Onnxify.Cast>(0, out var leftCast)
            || !context.TryGetNode<Onnxify.Cast>(1, out var rightCast)
            || !context.TryGetNode<Onnxify.Less>(2, out var negative)
            || !TryGetBitShift(context, 3, "RIGHT", out var maskShift)
            || !TryGetGenericNode(context, 4, "BitwiseNot", 1, out var maskNot)
            || !TryGetBitShift(context, 5, "RIGHT", out var valueShift)
            || !TryGetGenericNode(context, 6, "BitwiseOr", 2, out var signExtended)
            || !context.TryGetNode<Onnxify.Cast>(7, out var negativeCast)
            || !context.TryGetNode<Onnxify.Cast>(8, out var positiveCast)
            || !context.TryGetNode<Onnxify.Where>(9, out var select)
            || negative is null || leftCast is null || rightCast is null || maskShift is null || maskNot is null
            || valueShift is null || signExtended is null || negativeCast is null || positiveCast is null || select is null
            || !TryResolveWidth(context.Graph, leftCast.Input.Name, out var signedType, out var signedCode, out var unsignedCode)
            || !TryResolveWidth(context.Graph, rightCast.Input.Name, out var rightType, out _, out var rightUnsignedCode)
            || rightType != signedType || rightUnsignedCode != unsignedCode
            || !TryGetAllOnesMask(signedType, out var maskValue)
            || !IsDefaultCast(leftCast, unsignedCode)
            || !IsDefaultCast(rightCast, unsignedCode)
            || !IsDefaultCast(negativeCast, signedCode)
            || !IsDefaultCast(positiveCast, signedCode)
            || !context.IsScalarConstant(negative.B.Name, 0d)
            || !IsScalarUnsignedConstant(context.Graph, maskShift.Inputs[0].Name, maskValue)
            || GetElementType(context.Graph, maskShift.Inputs[0].Name) != GetUnsignedType(signedType)
            || !string.Equals(negative.A.Name, leftCast.Input.Name, StringComparison.Ordinal)
            || !string.Equals(rightCast.Output.Name, maskShift.Inputs[1].Name, StringComparison.Ordinal)
            || !string.Equals(maskShift.Outputs[0].Name, maskNot.Inputs[0].Name, StringComparison.Ordinal)
            || !string.Equals(leftCast.Output.Name, valueShift.Inputs[0].Name, StringComparison.Ordinal)
            || !string.Equals(rightCast.Output.Name, valueShift.Inputs[1].Name, StringComparison.Ordinal)
            || !string.Equals(valueShift.Outputs[0].Name, signExtended.Inputs[0].Name, StringComparison.Ordinal)
            || !string.Equals(maskNot.Outputs[0].Name, signExtended.Inputs[1].Name, StringComparison.Ordinal)
            || !string.Equals(signExtended.Outputs[0].Name, negativeCast.Input.Name, StringComparison.Ordinal)
            || !string.Equals(valueShift.Outputs[0].Name, positiveCast.Input.Name, StringComparison.Ordinal)
            || !string.Equals(negative.C.Name, select.Condition.Name, StringComparison.Ordinal)
            || !string.Equals(negativeCast.Output.Name, select.X.Name, StringComparison.Ordinal)
            || !string.Equals(positiveCast.Output.Name, select.Y.Name, StringComparison.Ordinal)
            || !context.CanCollapse(10))
        {
            return false;
        }

        operation = context.CreateCompositeStep(
            this,
            [leftCast.Input.Name, rightCast.Input.Name],
            select.Output.Name,
            10);
        consumedNodeCount = 10;
        return true;
    }

    private static bool TryGetAllOnesMask(CompilerElementType type, out ulong value)
    {
        (value, var supported) = type switch
        {
            CompilerElementType.Int8 => (byte.MaxValue, true),
            CompilerElementType.Int32 => (uint.MaxValue, true),
            CompilerElementType.Int64 => (ulong.MaxValue, true),
            _ => (0UL, false),
        };
        return supported;
    }

    private static CompilerElementType? GetUnsignedType(CompilerElementType type)
    {
        return type switch
        {
            CompilerElementType.Int8 => CompilerElementType.UInt8,
            CompilerElementType.Int32 => CompilerElementType.UInt32,
            CompilerElementType.Int64 => CompilerElementType.UInt64,
            _ => null,
        };
    }

    private static CompilerElementType? GetElementType(OnnxGraph graph, string name)
    {
        return graph.GetValue(name) switch
        {
            OnnxValue { Type: OnnxTensorType tensorType } => CompilerElementTypeMap.FromSystemType(tensorType.Type),
            OnnxTensor tensor => CompilerElementTypeMap.FromSystemType(tensor.DataType),
            _ => null,
        };
    }
}
