using Onnxify;

namespace Onnxify.Compiler.Operators;

internal static class BitwiseTypeValidation
{
    public static string? ValidateMatchingOutputType(
        OnnxNode node,
        IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        if (node.Inputs.Count == 0
            || node.Outputs.Count == 0
            || !knownTypes.TryGetValue(node.Inputs[0].Name, out var inputType)
            || inputType is not CompilerTensorType inputTensorType
            || !knownTypes.TryGetValue(node.Outputs[0].Name, out var outputType)
            || outputType is not CompilerTensorType outputTensorType
            || inputTensorType.ElementType == outputTensorType.ElementType)
        {
            return null;
        }

        return $"ONNX {node.OpType} input and output element types must match.";
    }
}

internal abstract class BitwiseBinaryOperator<TNode>(string name, string methodName)
    : BinaryOperator<TNode>(name, methodName, supportsBroadcast: true)
    where TNode : OnnxNode
{
    private static readonly IReadOnlyCollection<CompilerElementType> SUPPORTED_INPUT_TYPES =
    [
        CompilerElementType.Int8,
        CompilerElementType.Int16,
        CompilerElementType.Int32,
        CompilerElementType.Int64,
        CompilerElementType.UInt8,
    ];

    public override CompilerOperationCapability Capability => CompilerOperationCapability.Bidirectional;

    protected override string PrintTorchSharp(TNode node, CompilerSourceSpan? span)
    {
        var left = CompilerCSharpNaming.Identifier(node.Inputs[0].Name);
        var right = CompilerCSharpNaming.Identifier(node.Inputs[1].Name);
        return $"torch.{MethodName}({left}, {right})";
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        var operands = expression switch
        {
            CompilerBinaryExpression binary => new[] { binary.Left, binary.Right },
            CompilerInvocationExpression => (context.Receiver is null
                    ? Array.Empty<CompilerExpression>()
                    : [context.Receiver])
                .Concat(context.Invocation?.Arguments ?? Array.Empty<CompilerExpression>())
                .ToArray(),
            _ => Array.Empty<CompilerExpression>(),
        };
        if (operands.Length != 2)
        {
            throw context.Unsupported(expression, $"TorchSharp {OnnxName} export requires two tensor operands.");
        }

        if (!context.TryGetTensorElementType(operands[0], out var leftType)
            || !context.TryGetTensorElementType(operands[1], out var rightType))
        {
            throw context.Unsupported(expression, $"TorchSharp {OnnxName} export requires statically known tensor element types.");
        }

        if (leftType != rightType)
        {
            throw context.Unsupported(expression, $"TorchSharp {OnnxName} requires matching tensor element types; found '{leftType}' and '{rightType}'.");
        }

        if (leftType == CompilerElementType.Boolean)
        {
            var logicalName = OnnxName switch
            {
                "BitwiseAnd" => "And",
                "BitwiseOr" => "Or",
                "BitwiseXor" => "Xor",
                _ => throw new InvalidOperationException($"Unexpected Boolean bitwise operation '{OnnxName}'."),
            };
            if (!CompilerOperatorRegistry.TryGetOnnx(string.Empty, logicalName, out var logicalOperator)
                || logicalOperator is null)
            {
                throw context.Unsupported(expression, $"Boolean lowering for '{OnnxName}' has no registered ONNX logical operator.");
            }

            context.AddOperation(logicalOperator, operands.Select(static operand => new CompilerValueReference(((CompilerReferenceExpression)operand).Name)), span: expression.Span);
            return true;
        }

        if (!SUPPORTED_INPUT_TYPES.Contains(leftType))
        {
            throw context.Unsupported(expression, $"TorchSharp {OnnxName} does not support tensor element type '{leftType}'.");
        }

        context.AddOperation(this, operands.Select(static operand => new CompilerValueReference(((CompilerReferenceExpression)operand).Name)), span: expression.Span);
        return true;
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = ValidateBroadcast(node, knownTypes);
        var inputTypeError = broadcastError ?? ValidateKnownInputElementTypes(
            node,
            knownTypes,
            SUPPORTED_INPUT_TYPES,
            "TorchLib's integer bitwise converter and ONNX Runtime CPU kernels support Int8/16/32/64 and UInt8.");
        return inputTypeError ?? BitwiseTypeValidation.ValidateMatchingOutputType(node, knownTypes);
    }
}

[CompilerTorchOperator("aten::bitwise_and.Tensor")]
[CompilerTorchOperator("aten::bitwise_and.Scalar")]
[CompilerTorchOperator("aten::bitwise_and.Scalar_Tensor")]
[CompilerTorchOperator("_operator::and_")]
internal sealed class BitwiseAndOperator() : BitwiseBinaryOperator<Onnxify.BitwiseAnd>("BitwiseAnd", "bitwise_and");

[CompilerTorchOperator("aten::bitwise_or.Tensor")]
[CompilerTorchOperator("aten::bitwise_or.Scalar")]
[CompilerTorchOperator("aten::bitwise_or.Scalar_Tensor")]
[CompilerTorchOperator("_operator::or_")]
internal sealed class BitwiseOrOperator() : BitwiseBinaryOperator<Onnxify.BitwiseOr>("BitwiseOr", "bitwise_or");

[CompilerTorchOperator("aten::bitwise_xor.Tensor")]
[CompilerTorchOperator("aten::bitwise_xor.Scalar")]
[CompilerTorchOperator("aten::bitwise_xor.Scalar_Tensor")]
internal sealed class BitwiseXorOperator() : BitwiseBinaryOperator<Onnxify.BitwiseXor>("BitwiseXor", "bitwise_xor");

[CompilerTorchOperator("aten::bitwise_not")]
internal sealed class BitwiseNotOperator() : UnaryOperator<Onnxify.BitwiseNot>("BitwiseNot", "bitwise_not")
{
    private static readonly IReadOnlyCollection<CompilerElementType> SUPPORTED_INPUT_TYPES =
    [
        CompilerElementType.Int8,
        CompilerElementType.Int16,
        CompilerElementType.Int32,
        CompilerElementType.Int64,
        CompilerElementType.UInt8,
    ];

    public override CompilerOperationCapability Capability => CompilerOperationCapability.Bidirectional;

    protected override string PrintTorchSharp(Onnxify.BitwiseNot node, CompilerSourceSpan? span)
    {
        return $"torch.bitwise_not({CompilerCSharpNaming.Identifier(node.Inputs[0].Name)})";
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        var operand = expression switch
        {
            CompilerUnaryExpression unary => unary.Expression,
            CompilerInvocationExpression invocation when invocation.Arguments.Count == 1 => invocation.Arguments[0],
            CompilerInvocationExpression when context.Receiver is not null => context.Receiver,
            _ => throw context.Unsupported(expression, "TorchSharp bitwise_not export requires one tensor operand."),
        };
        if (!context.TryGetTensorElementType(operand, out var elementType))
        {
            throw context.Unsupported(expression, "TorchSharp bitwise_not export requires a statically known tensor element type.");
        }

        if (elementType == CompilerElementType.Boolean)
        {
            if (!CompilerOperatorRegistry.TryGetOnnx(string.Empty, "Not", out var logicalNot)
                || logicalNot is null)
            {
                throw context.Unsupported(expression, "Boolean bitwise_not lowering has no registered ONNX logical operator.");
            }

            context.AddOperation(logicalNot, [new CompilerValueReference(((CompilerReferenceExpression)operand).Name)], span: expression.Span);
            return true;
        }

        if (!SUPPORTED_INPUT_TYPES.Contains(elementType))
        {
            throw context.Unsupported(expression, $"TorchSharp bitwise_not does not support tensor element type '{elementType}'.");
        }

        context.AddOperation(this, [context.RequireTensorReference(operand, OnnxName)], span: expression.Span);
        return true;
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var inputTypeError = ValidateKnownInputElementTypes(
            node,
            knownTypes,
            SUPPORTED_INPUT_TYPES,
            "TorchLib's integer bitwise converter and ONNX Runtime CPU kernels support Int8/16/32/64 and UInt8.");
        return inputTypeError ?? BitwiseTypeValidation.ValidateMatchingOutputType(node, knownTypes);
    }
}

internal sealed class BitShiftOperator() : CompilerOperator<Onnxify.BitShift>(CompilerOperatorIdentity.Onnx("BitShift"))
{
    private static readonly IReadOnlyCollection<CompilerElementType> SUPPORTED_INPUT_TYPES =
    [
        CompilerElementType.UInt8,
        CompilerElementType.UInt32,
        CompilerElementType.UInt64,
    ];

    public override CompilerOperationCapability Capability => CompilerOperationCapability.ImportOnly;
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 2;
    public override bool SupportsMultidirectionalBroadcast => true;
    public override IReadOnlyList<string> AttributeNames { get; } = ["direction"];
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [];

    protected override string PrintTorchSharp(Onnxify.BitShift node, CompilerSourceSpan? span)
    {
        var direction = node.Attributes
            .SingleOrDefault(static attribute => string.Equals(attribute.Name, "direction", StringComparison.Ordinal))?
            .GetValue() as string;
        var method = direction switch
        {
            "LEFT" => "bitwise_left_shift",
            "RIGHT" => "bitwise_right_shift",
            _ => throw Unsupported(span, "ONNX BitShift direction must be LEFT or RIGHT."),
        };
        var left = CompilerCSharpNaming.Identifier(node.Inputs[0].Name);
        var right = CompilerCSharpNaming.Identifier(node.Inputs[1].Name);
        return $"torch.{method}({left}, {right})";
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        throw context.Unsupported(
            expression,
            "TorchSharp bitwise shifts cannot be lowered directly to ONNX BitShift because signed inputs require width-specific casts and arithmetic right-shift correction.");
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var direction = node.Attributes
            .SingleOrDefault(static attribute => string.Equals(attribute.Name, "direction", StringComparison.Ordinal))?
            .GetValue() as string;
        if (direction is not ("LEFT" or "RIGHT"))
        {
            return "ONNX BitShift requires direction to be LEFT or RIGHT.";
        }

        var broadcastError = ValidateBroadcast(node, knownTypes);
        var inputTypeError = broadcastError ?? ValidateKnownInputElementTypes(
            node,
            knownTypes,
            SUPPORTED_INPUT_TYPES,
            "ONNX Runtime CPU BitShift kernels support UInt8, UInt32, and UInt64.");
        if (inputTypeError is not null)
        {
            return inputTypeError;
        }

        if (node.Inputs.Count >= 1
            && node.Outputs.Count >= 1
            && knownTypes.TryGetValue(node.Inputs[0].Name, out var inputType)
            && inputType is CompilerTensorType inputTensorType
            && knownTypes.TryGetValue(node.Outputs[0].Name, out var outputType)
            && outputType is CompilerTensorType outputTensorType
            && inputTensorType.ElementType != outputTensorType.ElementType)
        {
            return "ONNX BitShift output element type must match its input element types.";
        }

        return null;
    }
}
