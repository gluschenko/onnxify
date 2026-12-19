using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::logical_not")]
internal sealed class NotOperator() : UnaryOperator<Onnxify.Not>("Not", "logical_not", ["torch.logical_not", "Tensor.logical_not"])
{
    public override CompilerElementType? OutputElementType => CompilerElementType.Boolean;
    public override IReadOnlyList<CompilerElementType?> InputElementTypes => [CompilerElementType.Boolean];
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } =
    [
        CompilerTorchSharpForm.Call("torch.logical_not"),
        CompilerTorchSharpForm.Call("Tensor.logical_not"),
        CompilerTorchSharpForm.Unary("!"),
    ];
    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var inputTypeError = ValidateKnownInputElementTypes(
            node,
            knownTypes,
            PointwiseSupportedElementTypes.Boolean,
            "the ONNX Runtime CPU logical kernel accepts Boolean inputs only.");
        return inputTypeError ?? ValidateOutputElementType(node, knownTypes, CompilerElementType.Boolean);
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        var operand = expression switch
        {
            CompilerUnaryExpression unary => unary.Expression,
            CompilerInvocationExpression invocation when context.Receiver is not null && invocation.Arguments.Count == 0 => context.Receiver,
            CompilerInvocationExpression invocation when context.Receiver is null && invocation.Arguments.Count == 1 => invocation.Arguments[0],
            _ => throw context.Unsupported(expression, "TorchSharp logical_not requires exactly one tensor input."),
        };

        var input = context.RequireTensorReference(operand, OnnxName);
        var inputType = context.Inputs.First(value => string.Equals(value.Name, input.Name, StringComparison.Ordinal)).Type as CompilerTensorType;
        if (inputType is null || !LogicalCastableInputTypes.Contains(inputType.ElementType))
        {
            throw context.Unsupported(operand, "TorchSharp logical_not requires a statically known Boolean or numeric tensor type that ONNX Runtime can cast to Boolean.");
        }

        if (inputType.ElementType != CompilerElementType.Boolean)
        {
            var castOutputName = context.Builder.NextValueName("__logical_not_to_bool");
            context.Builder.AddIntermediateValue(new CompilerValue(
                castOutputName,
                new CompilerTensorType(CompilerElementType.Boolean, inputType.Dimensions),
                expression.Span));
            context.Builder.AddOperation(new CastOperator().CreateNode(
                $"{castOutputName}__cast",
                [input],
                [new CompilerValueReference(castOutputName)],
                [new CompilerAttribute("to", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, 9))],
                expression.Span));
            input = new CompilerValueReference(castOutputName);
        }

        context.AddOperation(this, [input], span: expression.Span);
        return true;
    }

    protected override string PrintTorchSharp(Onnxify.Not node, CompilerSourceSpan? span)
    {
        return $"torch.logical_not({CompilerCSharpNaming.Identifier(node.Inputs[0].Name)})";
    }
}

