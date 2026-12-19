using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::pow.Tensor_Tensor")]
[CompilerTorchOperator("aten::pow.Tensor_Scalar")]
[CompilerTorchOperator("aten::pow.Scalar")]
[CompilerTorchOperator("_operator::pow")]
internal sealed class PowOperator() : BinaryOperator<Onnxify.Pow>("Pow", "pow", true)
{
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

        if (operands.Count == 2
            && operands[0] is CompilerReferenceExpression baseReference
            && operands[1] is CompilerLiteralExpression { Literal: CompilerFloatingPointLiteral }
            && context.Inputs.FirstOrDefault(input => string.Equals(input.Name, baseReference.Name, StringComparison.Ordinal))?.Type
                is CompilerTensorType { ElementType: CompilerElementType.Int32 or CompilerElementType.Int64 } baseType)
        {
            if (context.Outputs[0].Type is CompilerTensorType outputType
                && outputType.ElementType != CompilerElementType.Float32)
            {
                throw context.Unsupported(expression, "TorchSharp Pow with an integer tensor base and floating scalar exponent must produce Float32.");
            }

            if (!context.TryAddScalarInitializer(this, 1, operands[1], out var exponent, CompilerElementType.Float32))
            {
                throw context.Unsupported(operands[1], "TorchSharp Pow floating scalar exponent must be a compile-time literal.");
            }

            var castBaseName = $"__pow_float_base_{expression.Span?.Start ?? 0}";
            var castBase = new CompilerValueReference(castBaseName);
            context.Builder.AddIntermediateValue(new CompilerValue(
                castBaseName,
                new CompilerTensorType(CompilerElementType.Float32, baseType.Dimensions),
                expression.Span));
            context.Builder.AddOperation(new CastOperator().CreateNode(
                $"__pow_cast_base_{expression.Span?.Start ?? 0}",
                [new CompilerValueReference(baseReference.Name)],
                [castBase],
                [new CompilerAttribute("to", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, 1))],
                expression.Span));
            context.AddOperation(this, [castBase, exponent], span: expression.Span);
            return true;
        }

        return base.TryScanTorchSharpExpression(context, expression);
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        if (broadcastError is not null)
        {
            return broadcastError;
        }

        var inputTypeError = ValidateKnownInputElementTypes(
            node,
            knownTypes,
            PointwiseSupportedElementTypes.Pow,
            "ONNX Runtime CPU Pow supports Float16/32/64 and Int32/64 inputs in this build.",
            requireMatchingTypes: false);
        if (inputTypeError is not null)
        {
            return inputTypeError;
        }

        if (node.Inputs.Count >= 2
            && knownTypes.TryGetValue(node.Inputs[0].Name, out var baseType)
            && baseType is CompilerTensorType baseTensorType
            && knownTypes.TryGetValue(node.Inputs[1].Name, out var exponentType)
            && exponentType is CompilerTensorType exponentTensorType
            && (baseTensorType.ElementType == CompilerElementType.Float16
                || exponentTensorType.ElementType == CompilerElementType.Float16)
            && baseTensorType.ElementType != exponentTensorType.ElementType)
        {
            return "ONNX Runtime CPU Pow supports Float16 only when both inputs are Float16; mixed Float16 input types are not registered on CPU.";
        }

        if (node.Inputs.Count >= 1
            && node.Outputs.Count >= 1
            && knownTypes.TryGetValue(node.Inputs[0].Name, out baseType)
            && baseType is CompilerTensorType knownBaseType
            && knownTypes.TryGetValue(node.Outputs[0].Name, out var outputType)
            && outputType is CompilerTensorType outputTensorType
            && knownBaseType.ElementType != outputTensorType.ElementType)
        {
            return "ONNX Pow output element type must match its base input element type.";
        }

        return null;
    }

    protected override string PrintTorchSharp(Onnxify.Pow node, CompilerSourceSpan? span)
    {
        return $"{CompilerCSharpNaming.Identifier(node.Inputs[0].Name)}.pow({CompilerCSharpNaming.Identifier(node.Inputs[1].Name)})";
    }

    protected override string PrintTorchSharp(
        Onnxify.Pow node,
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        var expression = PrintTorchSharp(node, operation.Span);
        if (!context.TryGetValueType(node.X.Name, out var baseValueType)
            || baseValueType is not CompilerTensorType baseTensorType
            || !context.TryGetValueType(node.Y.Name, out var exponentValueType)
            || exponentValueType is not CompilerTensorType exponentTensorType
            || baseTensorType.ElementType == exponentTensorType.ElementType
            || !context.TryGetValueType(node.Z.Name, out var outputValueType)
            || outputValueType is not CompilerTensorType outputTensorType)
        {
            return expression;
        }

        var scalarType = CompilerElementTypeMap.ToTorchSharpScalarTypeName(outputTensorType.ElementType);
        var result = $"({expression}).to_type(torch.ScalarType.{scalarType})";

        return result;
    }
}
