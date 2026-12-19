using Onnxify;

namespace Onnxify.Compiler.Operators;

internal static class LogicalCastableInputTypes
{
    private static readonly HashSet<CompilerElementType> CASTABLE =
    [
        CompilerElementType.Boolean,
        CompilerElementType.Float16,
        CompilerElementType.Float32,
        CompilerElementType.Float64,
        CompilerElementType.BFloat16,
        CompilerElementType.Int8,
        CompilerElementType.Int16,
        CompilerElementType.Int32,
        CompilerElementType.Int64,
        CompilerElementType.UInt8,
    ];

    public static bool Contains(CompilerElementType type) => CASTABLE.Contains(type);
}

internal abstract class LogicalBinaryMethodOperator<TNode>(string name, string methodName)
    : BinaryMethodOperator<TNode>(
        name,
        methodName,
        outputType: CompilerElementType.Boolean,
        inputTypes: [CompilerElementType.Boolean, CompilerElementType.Boolean])
    where TNode : OnnxNode
{
    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        IReadOnlyList<CompilerExpression> operands = expression switch
        {
            CompilerInvocationExpression invocation => (context.Receiver is null
                    ? Array.Empty<CompilerExpression>()
                    : [context.Receiver])
                .Concat(invocation.Arguments)
                .ToArray(),
            _ => Array.Empty<CompilerExpression>(),
        };

        if (operands.Count != 2)
        {
            throw context.Unsupported(expression, $"TorchSharp '{OnnxName}' requires exactly two tensor operands.");
        }

        var references = new CompilerValueReference[2];
        var inputTypes = new CompilerTensorType[2];
        for (var index = 0; index < operands.Count; index++)
        {
            var reference = context.RequireTensorReference(operands[index], OnnxName);
            var inputType = context.Inputs.First(value => string.Equals(value.Name, reference.Name, StringComparison.Ordinal)).Type as CompilerTensorType;
            if (inputType is null || !LogicalCastableInputTypes.Contains(inputType.ElementType))
            {
                throw context.Unsupported(operands[index], $"TorchSharp '{OnnxName}' requires statically known Boolean or numeric tensor inputs that ONNX Runtime can cast to Boolean.");
            }

            inputTypes[index] = inputType;
            references[index] = reference;
        }

        if (inputTypes[0].ElementType != inputTypes[1].ElementType)
        {
            throw context.Unsupported(expression, $"TorchSharp '{OnnxName}' requires matching input element types; found '{inputTypes[0].ElementType}' and '{inputTypes[1].ElementType}'.");
        }

        if (inputTypes[0].ElementType != CompilerElementType.Boolean)
        {
            var castOperator = new CastOperator();
            for (var index = 0; index < references.Length; index++)
            {
                var castOutputName = context.Builder.NextValueName($"__{OnnxName.ToLowerInvariant()}_to_bool");
                context.Builder.AddIntermediateValue(new CompilerValue(
                    castOutputName,
                    new CompilerTensorType(CompilerElementType.Boolean, inputTypes[index].Dimensions),
                    expression.Span));
                context.Builder.AddOperation(castOperator.CreateNode(
                    $"{castOutputName}__cast",
                    [references[index]],
                    [new CompilerValueReference(castOutputName)],
                    [new CompilerAttribute("to", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, 9))],
                    expression.Span));
                references[index] = new CompilerValueReference(castOutputName);
            }
        }

        context.AddOperation(this, references, span: expression.Span);
        return true;
    }
}
