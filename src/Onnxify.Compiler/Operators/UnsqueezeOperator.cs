using Onnxify;

namespace Onnxify.Compiler.Operators;

[CompilerTorchOperator("aten::unsqueeze")]
internal sealed class UnsqueezeOperator() : CompilerOperator<Onnxify.Unsqueeze>(CompilerOperatorIdentity.Onnx("Unsqueeze"))
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } =
    [
        CompilerTorchSharpForm.Call("torch.unsqueeze"),
        CompilerTorchSharpForm.Call("Tensor.unsqueeze"),
    ];

    public override int MinimumInputCount => 1;
    public override int MaximumInputCount => 2;
    public override IReadOnlyList<string> AttributeNames { get; } = ["axes"];

    public override CompilerOnnxStep ScanOnnx(OnnxNode node, string name, CompilerSourceSpan? span)
    {
        if (IsLegacyAttributeForm(node))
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

    public override void PrintOnnx(OnnxGraph graph, CompilerOnnxStep operation)
    {

        var node = operation.Node;
        if (node is Onnxify.Unsqueeze { Axes: not null })
        {
            graph.AddNode(node);
            return;
        }

        // Unsqueeze-13 changed axes from an attribute to a required tensor input.
        // Keep attribute-form nodes generic for models that retain the earlier opset.
        graph.AddNode(new OnnxNode(node.Name, node.OpType, node.Domain, node.DocString, node.Inputs, node.Outputs, node.Attributes));
    }

    protected override string PrintTorchSharp(Onnxify.Unsqueeze node, CompilerSourceSpan? span)
    {
        throw Unsupported(span, "Unsqueeze printing requires its static axes initializer.");
    }

    protected override string PrintTorchSharp(
        Onnxify.Unsqueeze node,
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        if (IsLegacyAttributeForm(operation.Node))
        {
            return PrintLegacyUnsqueeze(operation, context);
        }

        var data = CompilerCSharpNaming.Identifier(node.Data.Name);
        var axesName = CompilerCSharpNaming.Identifier(node.Axes.Name);
        var result = context.TryGetTensorInitializer(node.Axes.Name, out var axes)
            && axes is { ElementType: CompilerElementType.Int64, Values.Count: 1 }
            && axes.Values[0] is CompilerSignedIntegerLiteral axis
                ? $"{data}.unsqueeze({axis.Value})"
                : $"{data}.unsqueeze({axesName}.item<long>())";

        return result;
    }

    protected override string PrintTorchSharpCompatibility(
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        if (!IsLegacyAttributeForm(operation.Node))
        {
            throw Unsupported(
                operation.Span,
                $"Unsqueeze requires the generated node type '{nameof(Onnxify.Unsqueeze)}'."
            );
        }

        var result = PrintLegacyUnsqueeze(operation, context);

        return result;
    }

    /// <summary>
    /// Печатает прежнюю атрибутную форму Unsqueeze, нормализуя отрицательные оси по рангу результата.
    /// </summary>
    private static string PrintLegacyUnsqueeze(CompilerOnnxStep operation, CompilerTorchSharpPrintContext context)
    {
        if (operation.Node.Attributes
            .FirstOrDefault(static attribute => attribute.Name == "axes")
            ?.GetValue() is not long[] legacyAxes)
        {
            throw Unsupported(operation.Span, "Legacy Unsqueeze requires a static int64 axes attribute.");
        }

        var inputName = operation.Node.Inputs[0].Name;
        var input = CompilerCSharpNaming.Identifier(inputName);
        var inputRank = context.TryGetValueType(inputName, out var inputType)
            && inputType is CompilerTensorType { Dimensions: { } dimensions }
                ? dimensions.Count
                : (int?)null;
        var outputRank = inputRank is { } knownInputRank
            ? knownInputRank + legacyAxes.Length
            : (int?)null;
        if (outputRank is null && legacyAxes.Any(static axis => axis < 0))
        {
            throw Unsupported(
                operation.Span,
                "Legacy Unsqueeze with negative axes requires a statically known input rank."
            );
        }

        var rank = outputRank ?? 0;
        var normalizedAxes = legacyAxes
            .Select(axis => axis < 0 ? axis + rank : axis)
            .ToArray();
        if (normalizedAxes.Any(axis => axis < 0 || (outputRank is { } knownRank && axis >= knownRank))
            || normalizedAxes.Distinct().Count() != normalizedAxes.Length)
        {
            throw Unsupported(operation.Span, "Legacy Unsqueeze axes must be unique and within the output rank.");
        }

        var result = normalizedAxes
            .OrderBy(static axis => axis)
            .Aggregate(input, static (current, axis) => $"{current}.unsqueeze({axis})");

        return result;
    }

    public override string? ValidateOnnxNode(OnnxNode node, IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        if (IsLegacyAttributeForm(node))
        {
            return null;
        }

        if (!TryGetTypedNode(node, out var unsqueeze))
        {
            return $"Unsqueeze requires the generated node type '{nameof(Onnxify.Unsqueeze)}'.";
        }

        return knownTypes.TryGetValue(unsqueeze.Axes.Name, out var axesType)
            && axesType is CompilerTensorType { ElementType: not CompilerElementType.Int64 }
                ? "Unsqueeze axes input must have int64 element type."
                : null;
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
            throw context.Unsupported(expression, "TorchSharp unsqueeze requires a tensor input and one static axis.");
        }

        if ((context.Receiver is null && invocation.Arguments.Count != 2)
            || (context.Receiver is not null && invocation.Arguments.Count != 1))
        {
            throw context.Unsupported(expression, "TorchSharp unsqueeze accepts exactly one axis.");
        }

        var axis = axisExpression switch
        {
            CompilerLiteralExpression { Literal: CompilerSignedIntegerLiteral signed } => signed.Value,
            CompilerLiteralExpression { Literal: CompilerUnsignedIntegerLiteral unsigned } when unsigned.Value <= long.MaxValue => (long)unsigned.Value,
            CompilerUnaryExpression { Operator: "-", Expression: CompilerLiteralExpression { Literal: CompilerSignedIntegerLiteral signed } }
                when signed.Value != long.MinValue => -signed.Value,
            _ => throw context.Unsupported(axisExpression, "TorchSharp unsqueeze axis must be a compile-time integer."),
        };

        var input = context.RequireTensorReference(inputExpression, OnnxName);
        var inputType = context.Inputs.FirstOrDefault(value => string.Equals(value.Name, input.Name, StringComparison.Ordinal))?.Type as CompilerTensorType;
        if (inputType?.Dimensions is { } dimensions && (axis < -dimensions.Count - 1 || axis > dimensions.Count))
        {
            throw context.Unsupported(axisExpression, "TorchSharp unsqueeze axis is outside the input rank.");
        }

        var output = context.RequireSingleOutputEdge(this);
        var axesName = CompilerCSharpNaming.Identifier($"__unsqueeze_axes_{output.Name}");
        context.Builder.AddStateMember(
            new CompilerStateMember(
                axesName,
                CompilerStateMemberKind.Initializer,
                new CompilerTensorType(CompilerElementType.Int64, [new CompilerFixedDimension(1)]),
                new CompilerTensorLiteral(
                    CompilerElementType.Int64,
                    [new CompilerFixedDimension(1)],
                    [(CompilerScalarLiteral)new CompilerSignedIntegerLiteral(CompilerElementType.Int64, axis)])));

        var node = new Onnxify.Unsqueeze(
            "unsqueeze",
            new Onnxify.UnsqueezeInputOutputOptions
            {
                Data = new OnnxEdge(input.Name),
                Axes = new OnnxEdge(axesName),
                Expanded = output,
            });
        context.AddOperation(this, node, expression.Span);
        return true;
    }
}
