using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::type_as")]
internal sealed class CastLikeOperator() : CompilerOperator<Onnxify.CastLike>(CompilerOperatorIdentity.Onnx("CastLike"))
{
    private static readonly CompilerElementType[] _torchSharpTypes =
    [
        CompilerElementType.Float32,
        CompilerElementType.UInt8,
        CompilerElementType.Int8,
        CompilerElementType.Int16,
        CompilerElementType.Int32,
        CompilerElementType.Int64,
        CompilerElementType.Boolean,
        CompilerElementType.Float16,
        CompilerElementType.Float64,
        CompilerElementType.BFloat16,
    ];

    public override CompilerOperationCapability Capability => CompilerOperationCapability.Bidirectional;
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } =
        [CompilerTorchSharpForm.Call("Tensor.type_as")];
    public override IReadOnlyList<string> AttributeNames { get; } = ["round_mode", "saturate"];
    public override int MinimumInputCount => 2;
    public override int MaximumInputCount => 2;

    protected override string PrintTorchSharp(Onnxify.CastLike node, CompilerSourceSpan? span) =>
        $"{CompilerCSharpNaming.Identifier(node.Input.Name)}.type_as({CompilerCSharpNaming.Identifier(node.TargetType.Name)})";

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        if (node is not Onnxify.CastLike castLike)
        {
            return $"CastLike requires the generated node type '{nameof(Onnxify.CastLike)}'.";
        }

        if (castLike.Saturate is not (null or 1))
        {
            return "CastLike only supports the default saturate=1 behavior.";
        }

        if (castLike.RoundMode is not (null or "up"))
        {
            return "CastLike only supports the default round_mode='up' behavior.";
        }

        if (knownTypes.TryGetValue(castLike.Input.Name, out var inputType))
        {
            if (inputType is not CompilerTensorType inputTensorType)
            {
                return "CastLike input must have a tensor type.";
            }

            if (!_torchSharpTypes.Contains(inputTensorType.ElementType))
            {
                return $"CastLike input element type '{inputTensorType.ElementType}' is not supported by TorchSharp.";
            }
        }

        CompilerTensorType? targetTensorType = null;
        if (knownTypes.TryGetValue(castLike.TargetType.Name, out var targetType))
        {
            targetTensorType = targetType as CompilerTensorType;
            if (targetTensorType is null)
            {
                return "CastLike target type must be a tensor.";
            }

            if (!_torchSharpTypes.Contains(targetTensorType.ElementType))
            {
                return $"CastLike target element type '{targetTensorType.ElementType}' is not supported by TorchSharp.";
            }
        }

        if (knownTypes.TryGetValue(castLike.Output.Name, out var outputType))
        {
            if (outputType is not CompilerTensorType outputTensorType)
            {
                return "CastLike output must have a tensor type.";
            }

            if (!_torchSharpTypes.Contains(outputTensorType.ElementType))
            {
                return $"CastLike output element type '{outputTensorType.ElementType}' is not supported by TorchSharp.";
            }

            if (targetTensorType is not null && outputTensorType.ElementType != targetTensorType.ElementType)
            {
                return $"CastLike output element type '{outputTensorType.ElementType}' must match target element type '{targetTensorType.ElementType}'.";
            }
        }

        return null;
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        if (context.CallName != "Tensor.type_as"
            || context.Receiver is null
            || expression is not CompilerInvocationExpression { Arguments.Count: 1 } invocation)
        {
            throw context.Unsupported(expression, "Tensor.type_as requires a tensor receiver and one target tensor.");
        }

        var input = context.RequireTensorReference(context.Receiver, OnnxName);
        var target = context.RequireTensorReference(invocation.Arguments[0], OnnxName);
        var node = new Onnxify.CastLike(
            name: OnnxName.ToLowerInvariant(),
            options: new CastLikeInputOutputOptions
            {
                Input = new OnnxEdge(input.Name),
                TargetType = new OnnxEdge(target.Name),
                Output = context.RequireSingleOutputEdge(this),
                Saturate = 1,
            });
        context.AddOperation(this, node, expression.Span);
        return true;
    }
}
