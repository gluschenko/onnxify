using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

internal static class PointwiseSupportedElementTypes
{
    public static IReadOnlyCollection<CompilerElementType> Boolean { get; } = [CompilerElementType.Boolean];

    public static IReadOnlyCollection<CompilerElementType> FloatUnaryCpu { get; } =
    [CompilerElementType.Float32, CompilerElementType.Float64];

    public static IReadOnlyCollection<CompilerElementType> Float32UnaryCpu { get; } =
    [CompilerElementType.Float32];

    public static IReadOnlyCollection<CompilerElementType> Abs { get; } =
    [CompilerElementType.Float32, CompilerElementType.Float64, CompilerElementType.Int8,
        CompilerElementType.Int16, CompilerElementType.Int32, CompilerElementType.Int64, CompilerElementType.UInt8];

    public static IReadOnlyCollection<CompilerElementType> Neg { get; } =
    [CompilerElementType.Float32, CompilerElementType.Float64, CompilerElementType.Int8,
        CompilerElementType.Int16, CompilerElementType.Int32, CompilerElementType.Int64];

    public static IReadOnlyCollection<CompilerElementType> Sign { get; } =
    [CompilerElementType.Float16, CompilerElementType.Float32, CompilerElementType.Float64,
        CompilerElementType.BFloat16,
        CompilerElementType.Int8, CompilerElementType.Int16, CompilerElementType.Int32, CompilerElementType.Int64,
        CompilerElementType.UInt8];

    public static IReadOnlyCollection<CompilerElementType> Float16AndFloatCpu { get; } =
    [CompilerElementType.Float16, CompilerElementType.Float32, CompilerElementType.Float64];

    public static IReadOnlyCollection<CompilerElementType> Float16AndFloat32Cpu { get; } =
    [CompilerElementType.Float16, CompilerElementType.Float32];

    public static IReadOnlyCollection<CompilerElementType> FloatClassificationCpu { get; } =
    [CompilerElementType.Float16, CompilerElementType.Float32, CompilerElementType.Float64, CompilerElementType.BFloat16];

    public static IReadOnlyCollection<CompilerElementType> Relu { get; } =
    [CompilerElementType.Float16, CompilerElementType.Float32, CompilerElementType.Float64,
        CompilerElementType.Int8, CompilerElementType.Int32];

    public static IReadOnlyCollection<CompilerElementType> Float32ActivationCpu { get; } = [CompilerElementType.Float32];

    public static IReadOnlyCollection<CompilerElementType> LeakyReluCpu { get; } =
    [CompilerElementType.Float16, CompilerElementType.Float32];

    public static IReadOnlyCollection<CompilerElementType> Comparisons { get; } = new HashSet<CompilerElementType>
    {
        CompilerElementType.Float32,
        CompilerElementType.Float64,
        CompilerElementType.Int8,
        CompilerElementType.Int16,
        CompilerElementType.Int32,
        CompilerElementType.Int64,
        CompilerElementType.UInt8,
    };

    public static IReadOnlyCollection<CompilerElementType> Equality { get; } = new HashSet<CompilerElementType>(Comparisons)
    {
        CompilerElementType.Boolean,
    };

    public static IReadOnlyCollection<CompilerElementType> MaxMin { get; } = new HashSet<CompilerElementType>
    {
        CompilerElementType.Float16,
        CompilerElementType.Float32,
        CompilerElementType.Float64,
        CompilerElementType.Int8,
        CompilerElementType.Int32,
        CompilerElementType.Int64,
        CompilerElementType.UInt8,
    };

    public static IReadOnlyCollection<CompilerElementType> Pow { get; } = new HashSet<CompilerElementType>
    {
        CompilerElementType.Float16,
        CompilerElementType.Float32,
        CompilerElementType.Float64,
        CompilerElementType.Int32,
        CompilerElementType.Int64,
    };
}

// Groups operators that only configure shared behavior through constructor arguments or simple metadata overrides.
// Operators with custom scanning, validation, or emission logic live in dedicated files.
[CompilerTorchOperator("aten::abs")]
[CompilerTorchOperator("_operator::abs")]
internal sealed class AbsOperator() : UnaryMethodOperator<Onnxify.Abs>("Abs", "abs", supportedInputTypes: PointwiseSupportedElementTypes.Abs);

[CompilerTorchOperator("aten::acosh")]
internal sealed class AcoshOperator() : UnaryMethodOperator<Onnxify.Acosh>("Acosh", "acosh", supportedInputTypes: PointwiseSupportedElementTypes.Float32UnaryCpu);

[CompilerTorchOperator("aten::acos")]
internal sealed class AcosOperator() : UnaryMethodOperator<Onnxify.Acos>("Acos", "acos", supportedInputTypes: PointwiseSupportedElementTypes.Float32UnaryCpu);

[CompilerTorchOperator("aten::add.Tensor")]
[CompilerTorchOperator("aten::add.Scalar")]
[CompilerTorchOperator("_operator::add")]
internal sealed class AddOperator() : BinaryArithmeticOperator<Onnxify.Add>("Add", "add", "+")
{
    protected override bool AllowsExplicitDefaultAlpha => true;

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        // ONNXScript's aten_add converter lowers Boolean tensor inputs to logical Or.
        if (TryScanKnownBooleanInputsAsIdentity(context, expression, new IdentityOperator()))
        {
            return true;
        }

        return TryScanKnownBooleanInputsAsLogical(
                context,
                expression,
                new OrOperator(),
                allowsExplicitDefaultAlpha: true,
                allowsAnyNonZeroAlpha: true,
                allowsNumericBooleanScalar: true)
            || AlphaScaledBinaryLowering.TryScan(context, expression, this)
            || base.TryScanTorchSharpExpression(context, expression);
    }

    public override string? ValidateOnnxNode(
        OnnxNode node,
        IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var inputTypeError = ValidateKnownInputElementTypes(
            node,
            knownTypes,
            RealOrUInt8CpuTypes,
            "the ONNXScript TorchSharp converter and ONNX Runtime CPU kernel intersection does not include this type.");
        if (inputTypeError is not null)
        {
            return inputTypeError;
        }

        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        if (broadcastError is not null)
        {
            return broadcastError;
        }

        return ValidateSameTypedNumericInputs(
            node,
            knownTypes,
            "the ONNXScript TorchSharp converter and ONNX Runtime CPU kernel intersection does not include this type.",
            RealOrUInt8CpuTypes);
    }
}

[CompilerTorchOperator("aten::asinh")]
internal sealed class AsinhOperator() : UnaryMethodOperator<Onnxify.Asinh>("Asinh", "asinh", supportedInputTypes: PointwiseSupportedElementTypes.Float32UnaryCpu);

[CompilerTorchOperator("aten::asin")]
internal sealed class AsinOperator() : UnaryMethodOperator<Onnxify.Asin>("Asin", "asin", supportedInputTypes: PointwiseSupportedElementTypes.Float32UnaryCpu);

[CompilerTorchOperator("aten::atanh")]
internal sealed class AtanhOperator() : UnaryMethodOperator<Onnxify.Atanh>("Atanh", "atanh", supportedInputTypes: PointwiseSupportedElementTypes.Float32UnaryCpu);

[CompilerTorchOperator("aten::atan")]
internal sealed class AtanOperator() : UnaryMethodOperator<Onnxify.Atan>("Atan", "atan", supportedInputTypes: PointwiseSupportedElementTypes.Float32UnaryCpu);

[CompilerTorchOperator("aten::logical_and")]
internal sealed class AndOperator()
    : LogicalBinaryMethodOperator<Onnxify.And>("And", "logical_and")
{
    public override CompilerElementType? OutputElementType => CompilerElementType.Boolean;
    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        return broadcastError ?? ValidateKnownInputElementTypes(node, knownTypes, PointwiseSupportedElementTypes.Boolean,
            "the ONNX Runtime CPU logical kernel accepts Boolean inputs only.");
    }
}

[CompilerTorchOperator("aten::ceil")]
internal sealed class CeilOperator() : UnaryMethodOperator<Onnxify.Ceil>("Ceil", "ceil", supportedInputTypes: PointwiseSupportedElementTypes.FloatUnaryCpu);

[CompilerTorchOperator("aten::cosh")]
internal sealed class CoshOperator() : UnaryMethodOperator<Onnxify.Cosh>("Cosh", "cosh", supportedInputTypes: PointwiseSupportedElementTypes.Float32UnaryCpu);

[CompilerTorchOperator("aten::cos")]
internal sealed class CosOperator() : UnaryMethodOperator<Onnxify.Cos>("Cos", "cos", supportedInputTypes: PointwiseSupportedElementTypes.Float32UnaryCpu);

[CompilerTorchOperator("aten::div.Tensor")]
[CompilerTorchOperator("aten::div.Tensor_mode")]
[CompilerTorchOperator("aten::div.Scalar_mode")]
[CompilerTorchOperator("aten::div.Scalar")]
[CompilerTorchOperator("_operator::truediv")]
[CompilerTorchOperator("aten::divide.Tensor")]
[CompilerTorchOperator("aten::divide.Scalar")]
[CompilerTorchOperator("aten::true_divide.Tensor")]
[CompilerTorchOperator("aten::true_divide.Scalar")]
internal sealed class DivOperator() : BinaryArithmeticOperator<Onnxify.Div>(
    "Div",
    "div",
    "/",
    ["torch.div", "Tensor.div", "torch.divide", "Tensor.divide", "torch.true_divide", "Tensor.true_divide"])
{
    protected override bool AllowsExplicitNullOptionalArgument => true;

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        IReadOnlyList<CompilerExpression> operands = expression switch
        {
            CompilerBinaryExpression binary => [binary.Left, binary.Right],
            CompilerInvocationExpression invocation => (context.Receiver is null
                    ? Array.Empty<CompilerExpression>()
                    : [context.Receiver])
                .Concat(invocation.Arguments)
                .ToArray(),
            _ => [],
        };

        if (operands.Count != 3)
        {
            return base.TryScanTorchSharpExpression(context, expression);
        }

        if (operands[2] is CompilerLiteralExpression { Literal: CompilerNullLiteral })
        {
            if (operands[0] is CompilerReferenceExpression integerReference
                && context.Inputs.FirstOrDefault(input => string.Equals(input.Name, integerReference.Name, StringComparison.Ordinal))?.Type
                    is CompilerTensorType { ElementType: CompilerElementType.Int8 or CompilerElementType.Int16 or CompilerElementType.Int32 or CompilerElementType.Int64 } integerType)
            {
                return TryScanIntegerDivAsFloat(context, expression, integerReference, operands[1], integerType);
            }

            return base.TryScanTorchSharpExpression(context, expression);
        }

        if (operands[2] is not CompilerLiteralExpression { Literal: CompilerStringLiteral mode }
            || mode.Value is not ("floor" or "trunc"))
        {
            throw context.Unsupported(expression, "TorchSharp div rounding_mode must be the compile-time string 'floor' or 'trunc'.");
        }

        if (operands[0] is not CompilerReferenceExpression leftReference)
        {
            throw context.Unsupported(expression, "TorchSharp div rounding modes require a tensor as the first operand.");
        }

        var leftInput = context.Inputs.FirstOrDefault(input => string.Equals(input.Name, leftReference.Name, StringComparison.Ordinal));
        if (leftInput?.Type is not CompilerTensorType leftType)
        {
            throw context.Unsupported(expression, "TorchSharp div rounding modes require a statically known tensor input type.");
        }

        var rightReference = operands[1] as CompilerReferenceExpression;
        var rightIsTensor = rightReference is not null;
        var integerInput = leftType.ElementType is CompilerElementType.Int8 or CompilerElementType.Int16
            or CompilerElementType.Int32 or CompilerElementType.Int64;
        CompilerValueReference rightValue;
        CompilerTensorType? rightTensorType = null;
        if (rightReference is { } rightTensorReference)
        {
            var rightInput = context.Inputs.FirstOrDefault(
                input => string.Equals(input.Name, rightTensorReference.Name, StringComparison.Ordinal)
            );
            if (rightInput?.Type is not CompilerTensorType rightType || rightType.ElementType != leftType.ElementType)
            {
                throw context.Unsupported(expression, "TorchSharp div rounding modes require matching, statically known tensor input types.");
            }

            rightTensorType = rightType;
            rightValue = new CompilerValueReference(rightTensorReference.Name);
        }
        else if (!context.TryAddScalarInitializer(
            this,
            1,
            operands[1],
            out rightValue,
            integerInput ? CompilerElementType.Float32 : leftType.ElementType))
        {
            throw context.Unsupported(expression, "TorchSharp div rounding modes require a tensor or compile-time scalar second operand.");
        }

        var outputName = context.Outputs[0].Name;
        var divName = $"__div_mode_div_{expression.Span?.Start ?? 0}";
        var divOutputName = $"{divName}_output";
        var outputType = context.Outputs[0].Type as CompilerTensorType;
        if (outputType is not null && outputType.ElementType != leftType.ElementType)
        {
            throw context.Unsupported(expression, "TorchSharp div rounding-mode output must preserve the tensor input element type.");
        }

        if (integerInput)
        {
            var castLeftName = $"__div_mode_left_float_{expression.Span?.Start ?? 0}";
            var castRightName = $"__div_mode_right_float_{expression.Span?.Start ?? 0}";
            var roundedName = $"__div_mode_rounded_{expression.Span?.Start ?? 0}";
            var leftCast = new CompilerValueReference(castLeftName);
            var rightCast = rightIsTensor ? new CompilerValueReference(castRightName) : rightValue;
            var rounded = new CompilerValueReference(roundedName);
            context.Builder.AddIntermediateValue(new CompilerValue(
                castLeftName,
                new CompilerTensorType(CompilerElementType.Float32, leftType.Dimensions),
                expression.Span));
            if (rightIsTensor && rightTensorType is { } knownRightType)
            {
                context.Builder.AddIntermediateValue(new CompilerValue(
                    castRightName,
                    new CompilerTensorType(CompilerElementType.Float32, knownRightType.Dimensions),
                    expression.Span));
            }
            context.Builder.AddIntermediateValue(new CompilerValue(
                divOutputName,
                new CompilerTensorType(CompilerElementType.Float32, outputType?.Dimensions),
                expression.Span));
            context.Builder.AddIntermediateValue(new CompilerValue(
                roundedName,
                new CompilerTensorType(CompilerElementType.Float32, outputType?.Dimensions),
                expression.Span));
            var castOperator = new CastOperator();
            context.Builder.AddOperation(castOperator.CreateNode(
                $"__div_mode_cast_left_{expression.Span?.Start ?? 0}",
                [new CompilerValueReference(leftReference.Name)],
                [leftCast],
                [new CompilerAttribute("to", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, 1))],
                expression.Span));
            if (rightIsTensor)
            {
                context.Builder.AddOperation(castOperator.CreateNode(
                    $"__div_mode_cast_right_{expression.Span?.Start ?? 0}",
                    [rightValue],
                    [rightCast],
                    [new CompilerAttribute("to", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, 1))],
                    expression.Span));
            }
            context.Builder.AddOperation(CreateNode(
                divName,
                [leftCast, rightCast],
                [new CompilerValueReference(divOutputName)],
                span: expression.Span));
            CompilerOperator integerRoundOperator = mode.Value == "floor" ? new FloorOperator() : new TruncOperator();
            context.Builder.AddOperation(integerRoundOperator.CreateNode(
                $"__div_mode_{mode.Value}_{expression.Span?.Start ?? 0}",
                [new CompilerValueReference(divOutputName)],
                [rounded],
                span: expression.Span));
            var targetTypeCode = leftType.ElementType switch
            {
                CompilerElementType.Int8 => 3,
                CompilerElementType.Int16 => 5,
                CompilerElementType.Int32 => 6,
                CompilerElementType.Int64 => 7,
                _ => throw new InvalidOperationException("Unreachable integer div mode type."),
            };
            context.Builder.AddOperation(castOperator.CreateNode(
                $"__div_mode_cast_result_{expression.Span?.Start ?? 0}",
                [rounded],
                [new CompilerValueReference(outputName)],
                [new CompilerAttribute("to", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, targetTypeCode))],
                expression.Span));
            return true;
        }

        if (leftType.ElementType is not (CompilerElementType.Float32 or CompilerElementType.Float64))
        {
            throw context.Unsupported(expression, "TorchSharp div rounding modes require matching Float32/Float64 or signed integer tensor inputs.");
        }

        context.Builder.AddIntermediateValue(new CompilerValue(
            divOutputName,
            new CompilerTensorType(leftType.ElementType, outputType?.Dimensions),
            expression.Span));
        context.Builder.AddOperation(CreateNode(
            divName,
            [new CompilerValueReference(leftReference.Name), rightValue],
            [new CompilerValueReference(divOutputName)],
            span: expression.Span));

        CompilerOperator roundOperator = mode.Value == "floor" ? new FloorOperator() : new TruncOperator();
        context.Builder.AddOperation(roundOperator.CreateNode(
            $"__div_mode_{mode.Value}_{expression.Span?.Start ?? 0}",
            [new CompilerValueReference(divOutputName)],
            [new CompilerValueReference(outputName)],
            span: expression.Span));
        return true;
    }

    private bool TryScanIntegerDivAsFloat(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression,
        CompilerReferenceExpression leftReference,
        CompilerExpression rightExpression,
        CompilerTensorType leftType)
    {
        var rightReference = rightExpression as CompilerReferenceExpression;
        CompilerValueReference rightValue;
        CompilerTensorType? rightType = null;
        if (rightReference is not null)
        {
            rightType = context.Inputs.FirstOrDefault(input => string.Equals(input.Name, rightReference.Name, StringComparison.Ordinal))?.Type
                as CompilerTensorType;
            if (rightType?.ElementType != leftType.ElementType)
            {
                throw context.Unsupported(expression, "Integer TorchSharp div with rounding_mode=null requires matching, statically known input dtypes.");
            }

            rightValue = new CompilerValueReference(rightReference.Name);
        }
        else if (!context.TryAddScalarInitializer(this, 1, rightExpression, out rightValue, CompilerElementType.Float32))
        {
            throw context.Unsupported(expression, "Integer TorchSharp div with rounding_mode=null requires a tensor or compile-time scalar divisor.");
        }

        var output = context.Outputs[0];
        if (output.Type is CompilerTensorType outputType && outputType.ElementType != CompilerElementType.Float32)
        {
            throw context.Unsupported(expression, "Integer TorchSharp div with rounding_mode=null must produce Float32, matching ONNXScript promotion semantics.");
        }

        var suffix = expression.Span?.Start ?? 0;
        var leftCastName = $"__div_mode_left_float_{suffix}";
        var rightCastName = $"__div_mode_right_float_{suffix}";
        var rightCast = rightReference is null ? rightValue : new CompilerValueReference(rightCastName);
        context.Builder.AddIntermediateValue(new CompilerValue(
            leftCastName,
            new CompilerTensorType(CompilerElementType.Float32, leftType.Dimensions),
            expression.Span));
        if (rightType is { } tensorRightType)
        {
            context.Builder.AddIntermediateValue(new CompilerValue(
                rightCastName,
                new CompilerTensorType(CompilerElementType.Float32, tensorRightType.Dimensions),
                expression.Span));
        }
        var castOperator = new CastOperator();
        var floatTarget = new CompilerAttribute("to", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, 1));
        context.Builder.AddOperation(castOperator.CreateNode(
            $"__div_mode_cast_left_{suffix}",
            [new CompilerValueReference(leftReference.Name)],
            [new CompilerValueReference(leftCastName)],
            [floatTarget],
            expression.Span));
        if (rightReference is not null)
        {
            context.Builder.AddOperation(castOperator.CreateNode(
                $"__div_mode_cast_right_{suffix}",
                [rightValue],
                [rightCast],
                [floatTarget],
                expression.Span));
        }
        context.Builder.AddOperation(CreateNode(
            $"__div_mode_div_{suffix}",
            [new CompilerValueReference(leftCastName), rightCast],
            [new CompilerValueReference(output.Name)],
            span: expression.Span));
        return true;
    }

    public override string? ValidateOnnxNode(
        OnnxNode node,
        IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        if (broadcastError is not null)
        {
            return broadcastError;
        }

        return ValidateSameTypedNumericInputs(
            node,
            knownTypes,
            "TorchSharp aten_div promotion semantics differ because it promotes integer inputs to floating point.",
            FloatCpuTypes);
    }
}

[CompilerTorchOperator("aten::eq")]
[CompilerTorchOperator("aten::eq.Tensor")]
[CompilerTorchOperator("aten::eq.Scalar")]
[CompilerTorchOperator("_operator::eq")]
internal sealed class EqualOperator() : BinaryOperator<Onnxify.Equal>("Equal", "eq", true, CompilerElementType.Boolean, binaryToken: "==")
{
    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        return broadcastError ?? ValidateKnownInputElementTypes(
            node,
            knownTypes,
            PointwiseSupportedElementTypes.Equality,
            "the ONNX Runtime CPU Equal kernel does not register this element type.");
    }
}

[CompilerTorchOperator("aten::erf")]
[CompilerTorchOperator("aten::special_erf")]
internal sealed class ErfOperator() : UnaryMethodOperator<Onnxify.Erf>("Erf", "erf", supportedInputTypes: PointwiseSupportedElementTypes.Float16AndFloat32Cpu);

[CompilerTorchOperator("aten::exp")]
internal sealed class ExpOperator() : UnaryMethodOperator<Onnxify.Exp>("Exp", "exp", supportedInputTypes: PointwiseSupportedElementTypes.FloatUnaryCpu);

[CompilerTorchOperator("aten::floor")]
internal sealed class FloorOperator() : UnaryMethodOperator<Onnxify.Floor>("Floor", "floor", supportedInputTypes: PointwiseSupportedElementTypes.FloatUnaryCpu);

[CompilerTorchOperator("aten::gt.Tensor")]
[CompilerTorchOperator("aten::gt.Scalar")]
[CompilerTorchOperator("aten::greater.Tensor")]
[CompilerTorchOperator("_operator::gt")]
internal sealed class GreaterOperator() : BinaryOperator<Onnxify.Greater>(
    "Greater", "gt", true, CompilerElementType.Boolean, binaryToken: ">",
    forms: ["torch.gt", "Tensor.gt", "torch.greater", "Tensor.greater"])
{
    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        // ONNXScript's aten_gt Boolean branch is self AND NOT other.
        return TryScanKnownBooleanOrderedComparison(context, expression, new AndOperator(), negateLeft: false)
            || base.TryScanTorchSharpExpression(context, expression);
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes) => ValidateComparison(node, knownTypes);
    private static string? ValidateComparison(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = ValidateBroadcast(node, knownTypes);
        var inputTypeError = broadcastError ?? ValidateKnownInputElementTypes(
            node,
            knownTypes,
            PointwiseSupportedElementTypes.Comparisons,
            "the ONNX Runtime CPU comparison kernel does not register this element type.");
        return inputTypeError ?? ValidateOutputElementType(node, knownTypes, CompilerElementType.Boolean);
    }
}

[CompilerTorchOperator("aten::ge.Tensor")]
[CompilerTorchOperator("aten::ge.Scalar")]
[CompilerTorchOperator("aten::greater_equal.Tensor")]
[CompilerTorchOperator("_operator::ge")]
internal sealed class GreaterOrEqualOperator() : BinaryOperator<Onnxify.GreaterOrEqual>(
    "GreaterOrEqual", "ge", true, CompilerElementType.Boolean, binaryToken: ">=",
    forms: ["torch.ge", "Tensor.ge", "torch.greater_equal", "Tensor.greater_equal"])
{
    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        // ONNXScript's aten_ge Boolean branch is self OR NOT other.
        return TryScanKnownBooleanOrderedComparison(context, expression, new OrOperator(), negateLeft: false)
            || base.TryScanTorchSharpExpression(context, expression);
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        return broadcastError ?? ValidateKnownInputElementTypes(node, knownTypes, PointwiseSupportedElementTypes.Comparisons,
            "the ONNX Runtime CPU comparison kernel does not register this element type.");
    }
}

[CompilerTorchOperator("aten::isnan")]
internal sealed class IsNaNOperator() : UnaryMethodOperator<Onnxify.IsNaN>(
    "IsNaN",
    "isnan",
    CompilerElementType.Boolean,
    supportedInputTypes: PointwiseSupportedElementTypes.FloatClassificationCpu);

[CompilerTorchOperator("aten::lt.Tensor")]
[CompilerTorchOperator("aten::lt.Scalar")]
[CompilerTorchOperator("aten::less.Tensor")]
[CompilerTorchOperator("_operator::lt")]
internal sealed class LessOperator() : BinaryOperator<Onnxify.Less>(
    "Less", "lt", true, CompilerElementType.Boolean, binaryToken: "<",
    forms: ["torch.lt", "Tensor.lt", "torch.less", "Tensor.less"])
{
    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        // ONNXScript's aten_lt Boolean branch is other AND NOT self.
        return TryScanKnownBooleanOrderedComparison(context, expression, new AndOperator(), negateLeft: true)
            || base.TryScanTorchSharpExpression(context, expression);
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        return broadcastError ?? ValidateKnownInputElementTypes(node, knownTypes, PointwiseSupportedElementTypes.Comparisons,
            "the ONNX Runtime CPU comparison kernel does not register this element type.");
    }
}

[CompilerTorchOperator("aten::le.Tensor")]
[CompilerTorchOperator("aten::le.Scalar")]
[CompilerTorchOperator("aten::less_equal.Tensor")]
[CompilerTorchOperator("_operator::le")]
internal sealed class LessOrEqualOperator() : BinaryOperator<Onnxify.LessOrEqual>(
    "LessOrEqual", "le", true, CompilerElementType.Boolean, binaryToken: "<=",
    forms: ["torch.le", "Tensor.le", "torch.less_equal", "Tensor.less_equal"])
{
    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        // ONNXScript's aten_le Boolean branch is other OR NOT self.
        return TryScanKnownBooleanOrderedComparison(context, expression, new OrOperator(), negateLeft: true)
            || base.TryScanTorchSharpExpression(context, expression);
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        return broadcastError ?? ValidateKnownInputElementTypes(node, knownTypes, PointwiseSupportedElementTypes.Comparisons,
            "the ONNX Runtime CPU comparison kernel does not register this element type.");
    }
}

[CompilerTorchOperator("aten::log")]
internal sealed class LogOperator() : UnaryMethodOperator<Onnxify.Log>("Log", "log", supportedInputTypes: PointwiseSupportedElementTypes.FloatUnaryCpu);

[CompilerTorchOperator("aten::maximum")]
internal sealed class MaxOperator() : BinaryMethodOperator<Onnxify.Max>("Max", "maximum")
{
    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        // ONNXScript's aten_maximum converter lowers Boolean tensor inputs to logical Or.
        return TryScanKnownBooleanInputsAsLogical(context, expression, new OrOperator())
            || base.TryScanTorchSharpExpression(context, expression);
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        return broadcastError ?? ValidateKnownInputElementTypes(
            node,
            knownTypes,
            PointwiseSupportedElementTypes.MaxMin,
            "the ONNXScript aten_maximum converter and ONNX Runtime CPU kernel intersection does not include this type.");
    }
}

[CompilerTorchOperator("aten::minimum")]
internal sealed class MinOperator() : BinaryMethodOperator<Onnxify.Min>("Min", "minimum")
{
    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        // ONNXScript's aten_minimum converter lowers Boolean tensor inputs to logical And.
        return TryScanKnownBooleanInputsAsLogical(context, expression, new AndOperator())
            || base.TryScanTorchSharpExpression(context, expression);
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        return broadcastError ?? ValidateKnownInputElementTypes(
            node,
            knownTypes,
            PointwiseSupportedElementTypes.MaxMin,
            "the ONNXScript aten_minimum converter and ONNX Runtime CPU kernel intersection does not include this type.");
    }
}

[CompilerTorchOperator("aten::mul")]
[CompilerTorchOperator("aten::mul.Tensor")]
[CompilerTorchOperator("aten::multiply.Tensor")]
[CompilerTorchOperator("_operator::mul")]
internal sealed class MulOperator() : BinaryArithmeticOperator<Onnxify.Mul>(
    "Mul",
    "mul",
    "*",
    ["torch.mul", "Tensor.mul", "torch.multiply"])
{
    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        // ONNXScript's aten_mul converter lowers Boolean tensor inputs to logical And.
        return TryScanKnownBooleanInputsAsLogical(context, expression, new AndOperator())
            || base.TryScanTorchSharpExpression(context, expression);
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        return broadcastError ?? ValidateSameTypedNumericInputs(
            node,
            knownTypes,
            "the ONNXScript TorchSharp converter and ONNX Runtime CPU kernel intersection does not include this type.",
            RealOrUInt8CpuTypes);
    }
}

[CompilerTorchOperator("aten::logical_or")]
internal sealed class OrOperator()
    : LogicalBinaryMethodOperator<Onnxify.Or>("Or", "logical_or")
{
    public override CompilerElementType? OutputElementType => CompilerElementType.Boolean;
    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        return broadcastError ?? ValidateKnownInputElementTypes(node, knownTypes, PointwiseSupportedElementTypes.Boolean,
            "the ONNX Runtime CPU logical kernel accepts Boolean inputs only.");
    }
}

[CompilerTorchOperator("aten::logical_xor")]
internal sealed class XorOperator()
    : LogicalBinaryMethodOperator<Onnxify.Xor>("Xor", "logical_xor")
{
    public override CompilerElementType? OutputElementType => CompilerElementType.Boolean;
    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        return broadcastError ?? ValidateKnownInputElementTypes(node, knownTypes, PointwiseSupportedElementTypes.Boolean,
            "the ONNX Runtime CPU logical kernel accepts Boolean inputs only.");
    }
}

[CompilerTorchOperator("aten::reciprocal")]
internal sealed class ReciprocalOperator() : UnaryMethodOperator<Onnxify.Reciprocal>("Reciprocal", "reciprocal", supportedInputTypes: PointwiseSupportedElementTypes.FloatUnaryCpu);

internal sealed class SignOperator() : UnaryMethodOperator<Onnxify.Sign>("Sign", "sign", supportedInputTypes: PointwiseSupportedElementTypes.Sign)
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [];
    public override string? TorchSharpMethod => null;

    protected override string PrintTorchSharp(
        Onnxify.Sign node,
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        var input = CompilerCSharpNaming.Identifier(node.Input.Name);
        if (context.TryGetValueType(node.Input.Name, out var valueType)
            && valueType is CompilerTensorType { ElementType: CompilerElementType.Float32 or CompilerElementType.Float64 })
        {
            return $"torch.where(torch.isnan({input}), {input}, {input}.sign())";
        }

        return $"{input}.sign()";
    }
}

[CompilerTorchOperator("aten::sinh")]
internal sealed class SinhOperator() : UnaryMethodOperator<Onnxify.Sinh>("Sinh", "sinh", supportedInputTypes: PointwiseSupportedElementTypes.Float32UnaryCpu);

[CompilerTorchOperator("aten::sin")]
internal sealed class SinOperator() : UnaryMethodOperator<Onnxify.Sin>("Sin", "sin", supportedInputTypes: PointwiseSupportedElementTypes.FloatUnaryCpu);

[CompilerTorchOperator("aten::sqrt")]
internal sealed class SqrtOperator() : UnaryMethodOperator<Onnxify.Sqrt>("Sqrt", "sqrt", supportedInputTypes: PointwiseSupportedElementTypes.FloatUnaryCpu);

[CompilerTorchOperator("aten::sub.Tensor")]
[CompilerTorchOperator("aten::sub.Scalar")]
[CompilerTorchOperator("aten::subtract.Tensor")]
[CompilerTorchOperator("aten::subtract.Scalar")]
[CompilerTorchOperator("_operator::sub")]
internal sealed class SubOperator() : BinaryArithmeticOperator<Onnxify.Sub>(
    "Sub",
    "sub",
    "-",
    ["torch.sub", "Tensor.sub", "torch.subtract", "Tensor.subtract"])
{
    protected override bool AllowsExplicitDefaultAlpha => true;

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        return AlphaScaledBinaryLowering.TryScan(context, expression, this)
            || base.TryScanTorchSharpExpression(context, expression);
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        return broadcastError ?? ValidateSameTypedNumericInputs(
            node,
            knownTypes,
            "the ONNXScript aten_sub real-type converter and ONNX Runtime CPU kernel intersection does not include this type.",
            RealCpuTypes);
    }
}

[CompilerTorchOperator("aten::tan")]
internal sealed class TanOperator() : UnaryMethodOperator<Onnxify.Tan>("Tan", "tan", supportedInputTypes: PointwiseSupportedElementTypes.Float32UnaryCpu);

