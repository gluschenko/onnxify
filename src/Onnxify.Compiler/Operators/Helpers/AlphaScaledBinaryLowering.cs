namespace Onnxify.Compiler.Operators.Helpers;

internal static class AlphaScaledBinaryLowering
{
    public static bool TryScan(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression,
        CompilerOperator binaryOperator)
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
        if (operands.Count != 3
            || operands[2] is CompilerLiteralExpression
            {
                Literal: CompilerFloatingPointLiteral { Value: 1d }
                    or CompilerSignedIntegerLiteral { Value: 1 }
                    or CompilerUnsignedIntegerLiteral { Value: 1 },
            })
        {
            return false;
        }

        if (operands[2] is not CompilerLiteralExpression
            {
                Literal: CompilerFloatingPointLiteral
                    or CompilerSignedIntegerLiteral
                    or CompilerUnsignedIntegerLiteral
                    or CompilerBooleanLiteral,
            })
        {
            throw context.Unsupported(expression, $"TorchSharp {binaryOperator.OnnxName} alpha must be a compile-time numeric scalar.");
        }

        if (operands[0] is not CompilerReferenceExpression inputExpression)
        {
            throw context.Unsupported(expression, $"TorchSharp {binaryOperator.OnnxName} alpha requires the tensor input as its first operand.");
        }

        var input = context.RequireTensorReference(inputExpression, binaryOperator.OnnxName);
        var inputType = context.Inputs.First(value => string.Equals(value.Name, input.Name, StringComparison.Ordinal)).Type;
        if (inputType is not CompilerTensorType tensorType)
        {
            throw context.Unsupported(expression, $"TorchSharp {binaryOperator.OnnxName} alpha requires a statically known tensor element type.");
        }

        if (tensorType.ElementType == CompilerElementType.Unknown)
        {
            throw context.Unsupported(expression, $"TorchSharp {binaryOperator.OnnxName} alpha requires a statically known tensor element type.");
        }

        var other = operands[1] is CompilerReferenceExpression otherExpression
            ? context.RequireTensorReference(otherExpression, binaryOperator.OnnxName)
            : context.TryAddScalarInitializer(binaryOperator, 1, operands[1], out var scalarOther, tensorType.ElementType)
                ? scalarOther
                : throw context.Unsupported(operands[1], $"TorchSharp {binaryOperator.OnnxName} alpha requires a tensor or scalar-literal second operand.");
        var otherTensorType = context.Inputs.FirstOrDefault(value => string.Equals(value.Name, other.Name, StringComparison.Ordinal))?.Type
            as CompilerTensorType;
        var otherType = otherTensorType?.ElementType ?? tensorType.ElementType;
        if (otherType != tensorType.ElementType)
        {
            throw context.Unsupported(expression, $"TorchSharp {binaryOperator.OnnxName} alpha requires matching tensor element types.");
        }

        var multiply = new MulOperator();
        if (!context.TryAddScalarInitializer(multiply, 1, operands[2], out var alpha, otherType))
        {
            throw context.Unsupported(operands[2], $"TorchSharp {binaryOperator.OnnxName} alpha must be representable as a scalar initializer.");
        }

        var suffix = expression.Span?.Start ?? 0;
        var stem = binaryOperator.OnnxName.ToLowerInvariant();
        var scaledName = $"__{stem}_scaled_other_{suffix}";
        context.Builder.AddIntermediateValue(new CompilerValue(
            scaledName,
            new CompilerTensorType(otherType, otherTensorType?.Dimensions ?? Array.Empty<CompilerDimension>()),
            expression.Span));
        context.Builder.AddOperation(multiply.CreateNode(
            $"__{stem}_alpha_mul_{suffix}",
            [other, alpha],
            [new CompilerValueReference(scaledName)],
            span: expression.Span));
        context.AddOperation(binaryOperator, [input, new CompilerValueReference(scaledName)], span: expression.Span);
        return true;
    }
}
