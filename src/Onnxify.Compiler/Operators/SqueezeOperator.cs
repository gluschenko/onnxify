using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::squeeze.dim")]
internal sealed class SqueezeOperator() : CompilerOperator<Onnxify.Squeeze>(CompilerOperatorIdentity.Onnx("Squeeze"))
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } =
    [
        CompilerTorchSharpForm.Call("torch.squeeze"),
        CompilerTorchSharpForm.Call("Tensor.squeeze"),
    ];

    public override int MinimumInputCount => 1;
    public override int MaximumInputCount => 2;
    public override IReadOnlyList<string> AttributeNames { get; } = ["axes"];

    public override CompilerOnnxStep ScanOnnx(OnnxNode node, string name, CompilerSourceSpan? span)
    {
        if (node.GetType() == typeof(OnnxNode)
            && node.Inputs.Count == 1
            && node.Attributes.FirstOrDefault(static attribute => attribute.Name == "axes")?.GetValue() is long[])
        {
            return new CompilerOnnxStep(node, Descriptor, span, name);
        }

        return base.ScanOnnx(node, name, span);
    }

    internal override OnnxNode GetNodeForAnalysis(OnnxNode node)
    {
        return IsLegacyAttributeForm(node) ? node : base.GetNodeForAnalysis(node);
    }

    internal override CompilerOnnxStep PrepareOperationForTorchSharp(CompilerOnnxStep operation)
    {
        return IsLegacyAttributeForm(operation.Node)
            ? operation
            : base.PrepareOperationForTorchSharp(operation);
    }

    protected override string PrintTorchSharp(Onnxify.Squeeze node, CompilerSourceSpan? span)
    {
        throw Unsupported(span, "Squeeze requires its static axes initializer.");
    }

    protected override string PrintTorchSharp(
        Onnxify.Squeeze node,
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        if (IsLegacyAttributeForm(operation.Node))
        {
            return PrintLegacySqueeze(operation, context);
        }

        if (node.Axes is null
            || !context.TryGetTensorInitializer(node.Axes.Name, out var axes)
            || axes is not { ElementType: CompilerElementType.Int64, Values.Count: 1 }
            || axes.Values[0] is not CompilerSignedIntegerLiteral axis)
        {
            throw Unsupported(operation.Span, "Squeeze requires a static int64 axes initializer with exactly one axis.");
        }

        var result = $"{CompilerCSharpNaming.Identifier(node.Data.Name)}.squeeze({axis.Value})";

        return result;
    }

    protected override string PrintTorchSharpCompatibility(
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        if (!IsLegacyAttributeForm(operation.Node))
        {
            throw Unsupported(operation.Span, $"Squeeze requires the generated node type '{nameof(Onnxify.Squeeze)}'.");
        }

        var result = PrintLegacySqueeze(operation, context);

        return result;
    }

    /// <summary>
    /// Печатает прежнюю атрибутную форму Squeeze, нормализуя отрицательные оси по известному рангу входа.
    /// </summary>
    private static string PrintLegacySqueeze(CompilerOnnxStep operation, CompilerTorchSharpPrintContext context)
    {
        if (operation.Node.Attributes
            .FirstOrDefault(static attribute => attribute.Name == "axes")
            ?.GetValue() is not long[] legacyAxes)
        {
            throw Unsupported(operation.Span, "Legacy Squeeze requires a static int64 axes attribute.");
        }

        var inputName = operation.Node.Inputs[0].Name;
        var input = CompilerCSharpNaming.Identifier(inputName);
        var inputRank = context.TryGetValueType(inputName, out var inputType)
            && inputType is CompilerTensorType { Dimensions: { } dimensions }
                ? dimensions.Count
                : (int?)null;
        if (inputRank is null && legacyAxes.Any(static axis => axis < 0))
        {
            throw Unsupported(
                operation.Span,
                "Legacy Squeeze with negative axes requires a statically known input rank."
            );
        }

        var rank = inputRank ?? 0;
        var normalizedAxes = legacyAxes
            .Select(axis => axis < 0 ? axis + rank : axis)
            .ToArray();
        if (normalizedAxes.Any(axis => axis < 0 || (inputRank is { } knownRank && axis >= knownRank))
            || normalizedAxes.Distinct().Count() != normalizedAxes.Length)
        {
            throw Unsupported(operation.Span, "Legacy Squeeze axes must be unique and within the input rank.");
        }

        var result = normalizedAxes
            .OrderByDescending(static axis => axis)
            .Aggregate(input, static (current, axis) => $"{current}.squeeze({axis})");

        return result;
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        if (IsLegacyAttributeForm(node)
            && node.Outputs.Count == 1)
        {
            return null;
        }

        if (!TryGetTypedNode(node, out var squeeze))
        {
            return $"Squeeze requires the generated node type '{nameof(Onnxify.Squeeze)}'.";
        }

        if (squeeze.Axes is null)
        {
            return "Compiler Squeeze requires an explicit axes input.";
        }

        if (knownTypes.TryGetValue(squeeze.Axes.Name, out var axesType)
            && axesType is CompilerTensorType { ElementType: not CompilerElementType.Int64 })
        {
            return "Squeeze axes input must have int64 element type.";
        }

        return null;
    }

    private static bool IsLegacyAttributeForm(OnnxNode node)
    {
        return node.GetType() == typeof(OnnxNode)
            && node.Inputs.Count == 1
            && node.Attributes.FirstOrDefault(static attribute => attribute.Name == "axes")?.GetValue() is long[];
    }

    protected override bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        if (expression is not CompilerInvocationExpression invocation)
        {
            return false;
        }

        var inputExpression = context.Receiver ?? invocation.Arguments.FirstOrDefault();
        var axisExpression = context.Receiver is null
            ? invocation.Arguments.Skip(1).FirstOrDefault()
            : invocation.Arguments.FirstOrDefault();
        if (inputExpression is null || axisExpression is null)
        {
            throw context.Unsupported(expression, "TorchSharp squeeze requires a tensor input and one static axis.");
        }

        if ((context.Receiver is null && invocation.Arguments.Count != 2)
            || (context.Receiver is not null && invocation.Arguments.Count != 1))
        {
            throw context.Unsupported(expression, "TorchSharp squeeze accepts exactly one axis.");
        }

        var axis = axisExpression switch
        {
            CompilerLiteralExpression { Literal: CompilerSignedIntegerLiteral signed } => signed.Value,
            CompilerLiteralExpression { Literal: CompilerUnsignedIntegerLiteral unsigned } when unsigned.Value <= long.MaxValue => (long)unsigned.Value,
            CompilerUnaryExpression { Operator: "-", Expression: CompilerLiteralExpression { Literal: CompilerSignedIntegerLiteral signed } }
                when signed.Value != long.MinValue => -signed.Value,
            _ => throw context.Unsupported(axisExpression, "TorchSharp squeeze axis must be a compile-time integer."),
        };

        var input = context.RequireTensorReference(inputExpression, OnnxName);
        var inputType = context.Inputs.FirstOrDefault(value => string.Equals(value.Name, input.Name, StringComparison.Ordinal))?.Type as CompilerTensorType;
        if (inputType?.Dimensions is not { } dimensions || dimensions.Count == 0)
        {
            throw context.Unsupported(expression, "TorchSharp squeeze requires a known input rank to resolve its axis.");
        }

        var normalizedAxis = axis < 0 ? axis + dimensions.Count : axis;
        if (normalizedAxis < 0 || normalizedAxis >= dimensions.Count)
        {
            throw context.Unsupported(axisExpression, "TorchSharp squeeze axis is outside the input rank.");
        }

        if (dimensions[(int)normalizedAxis] is not CompilerFixedDimension { Value: 1 })
        {
            throw context.Unsupported(axisExpression, "TorchSharp squeeze can only map to ONNX when the selected dimension is statically known to be one.");
        }

        var output = context.RequireSingleOutputEdge(this);
        var axesName = CompilerCSharpNaming.Identifier($"__squeeze_axes_{output.Name}");
        context.Builder.AddStateMember(
            new CompilerStateMember(
                axesName,
                CompilerStateMemberKind.Initializer,
                new CompilerTensorType(CompilerElementType.Int64, [new CompilerFixedDimension(1)]),
                new CompilerTensorLiteral(
                    CompilerElementType.Int64,
                    [new CompilerFixedDimension(1)],
                    [(CompilerScalarLiteral)new CompilerSignedIntegerLiteral(CompilerElementType.Int64, normalizedAxis)])));

        var node = new Onnxify.Squeeze(
            "squeeze",
            new Onnxify.SqueezeInputOutputOptions
            {
                Data = new OnnxEdge(input.Name),
                Axes = new OnnxEdge(axesName),
                Squeezed = output,
            });
        context.AddOperation(this, node, expression.Span);
        return true;
    }
}
