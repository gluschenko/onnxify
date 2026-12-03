using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::where.self")]
[CompilerTorchOperator("aten::where.Scalar")]
[CompilerTorchOperator("aten::where.ScalarSelf")]
[CompilerTorchOperator("aten::where.ScalarOther")]
[CompilerTorchOperator("aten::masked_fill.Scalar")]
internal sealed class WhereOperator() : BroadcastOperator<Onnxify.Where>(CompilerOperatorIdentity.Onnx("Where"))
{
    private static readonly IReadOnlyCollection<CompilerElementType> SUPPORTED_VALUE_TYPES =
    [CompilerElementType.UInt8, CompilerElementType.Int32, CompilerElementType.Int64, CompilerElementType.Float32, CompilerElementType.Float64];

    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } =
    [
        CompilerTorchSharpForm.Call("torch.where"),
        CompilerTorchSharpForm.Call("Tensor.masked_fill"),
    ];
    public override int MinimumInputCount => 3;
    public override int MaximumInputCount => 3;
    public override bool SupportsMultidirectionalBroadcast => true;
    public override IReadOnlyList<CompilerElementType?> InputElementTypes { get; } = [CompilerElementType.Boolean, null, null];

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        var broadcastError = base.ValidateOnnxNode(node, knownTypes);
        if (broadcastError is not null)
        {
            return broadcastError;
        }

        if (node is not Onnxify.Where where)
        {
            return "Where requires the generated ONNX node type.";
        }

        if (knownTypes.TryGetValue(where.Condition.Name, out var conditionType)
            && conditionType is CompilerTensorType conditionTensor
            && conditionTensor.ElementType != CompilerElementType.Boolean)
        {
            return $"ONNX Where condition must be Boolean; found '{conditionTensor.ElementType}'.";
        }

        CompilerElementType? branchType = null;
        foreach (var branch in new[] { where.X, where.Y })
        {
            if (branch is null || !knownTypes.TryGetValue(branch.Name, out var branchCompilerType)
                || branchCompilerType is not CompilerTensorType tensorType)
            {
                continue;
            }

            if (!SUPPORTED_VALUE_TYPES.Contains(tensorType.ElementType))
            {
                return $"ONNX Where value type '{tensorType.ElementType}' is unsupported by the ONNX Runtime CPU kernel and TorchLib converter intersection.";
            }

            if (branchType is { } knownBranchType && knownBranchType != tensorType.ElementType)
            {
                return $"ONNX Where requires matching value element types; found '{knownBranchType}' and '{tensorType.ElementType}'.";
            }

            branchType ??= tensorType.ElementType;
        }

        if (branchType is { } selectedType && knownTypes.TryGetValue(where.Output.Name, out var outputType)
            && outputType is CompilerTensorType outputTensor && outputTensor.ElementType != selectedType)
        {
            return $"ONNX Where output type '{outputTensor.ElementType}' must match its value inputs '{selectedType}'.";
        }

        return null;
    }

    protected override string PrintTorchSharp(Onnxify.Where node, CompilerSourceSpan? span)
    {
        return $"torch.where({string.Join(", ", node.Inputs.Select(static input => input.Name))})";
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (expression is not CompilerInvocationExpression invocation)
        {
            return false;
        }

        if (context.CallName == "Tensor.masked_fill")
        {
            if (context.Receiver is null || invocation.Arguments.Count != 2)
            {
                throw context.Unsupported(expression, "Tensor.masked_fill requires a tensor receiver, a Boolean mask, and a tensor or compile-time scalar value.");
            }

            var mask = context.RequireTensorReference(invocation.Arguments[0], "Tensor.masked_fill");
            var self = context.RequireTensorReference(context.Receiver, "Tensor.masked_fill");
            CompilerValueReference value;
            var valueExpression = invocation.Arguments[1];
            if (valueExpression is CompilerReferenceExpression valueReference
                && context.Inputs.Any(input => string.Equals(input.Name, valueReference.Name, StringComparison.Ordinal)
                    && input.Type is CompilerTensorType))
            {
                value = new CompilerValueReference(valueReference.Name);
            }
            else if (context.Inputs.FirstOrDefault(input => !string.Equals(input.Name, mask.Name, StringComparison.Ordinal)
                         && input.Type is CompilerTensorType)?.Type is CompilerTensorType selfType
                     && context.TryAddScalarInitializer(this, 1, valueExpression, out var scalarValue, selfType.ElementType))
            {
                value = scalarValue;
            }
            else
            {
                throw context.Unsupported(valueExpression, "Tensor.masked_fill value must be a tensor input or a compile-time scalar literal.");
            }

            context.AddOperation(this, [mask, value, self], span: expression.Span);
            return true;
        }

        if (context.CallName != "torch.where" || invocation.Arguments.Count != 3)
        {
            throw context.Unsupported(expression, "torch.where requires a condition and two tensor or compile-time scalar values.");
        }

        var condition = context.RequireTensorReference(invocation.Arguments[0], "torch.where");
        var x = ResolveValue(invocation.Arguments[1], 1, invocation.Arguments[2]);
        var y = ResolveValue(invocation.Arguments[2], 2, invocation.Arguments[1]);
        context.AddOperation(this, [condition, x, y], span: expression.Span);
        return true;

        CompilerValueReference ResolveValue(CompilerExpression value, int index, CompilerExpression otherValue)
        {
            if (value is CompilerReferenceExpression reference
                && context.Inputs.Any(input => string.Equals(input.Name, reference.Name, StringComparison.Ordinal)
                    && input.Type is CompilerTensorType))
            {
                return new CompilerValueReference(reference.Name);
            }

            if (TryGetTensorElementType(otherValue, out var elementType)
                && context.TryAddScalarInitializer(this, index, value, out var scalar, elementType))
            {
                return scalar;
            }

            throw context.Unsupported(value, "torch.where value operands must be tensor inputs or compile-time scalar literals paired with a tensor value.");
        }

        bool TryGetTensorElementType(CompilerExpression value, out CompilerElementType elementType)
        {
            if (value is CompilerReferenceExpression reference
                && context.Inputs.FirstOrDefault(input => string.Equals(input.Name, reference.Name, StringComparison.Ordinal))?.Type
                    is CompilerTensorType tensorType)
            {
                elementType = tensorType.ElementType;
                return true;
            }

            elementType = default;
            return false;
        }
    }
}

