using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Onnxify;
using Onnxify.Compiler;

namespace Onnxify.Compiler.Operators;

internal abstract class CompilerOperator
{
    protected CompilerOperator(CompilerOperatorIdentity identity)
    {
        Identity = identity;
    }

    public CompilerOperatorIdentity Identity { get; }
    public string OnnxName => Identity.Name;
    public string OnnxDomain => Identity.Domain;
    public CompilerOperatorDescriptor Descriptor => new(Identity.Name, Identity.Domain, Capability, Constraints);
    public IReadOnlyList<string> TorchSharpNames => TorchSharpForms.Select(static form => form.Name).ToArray();
    public abstract Type NodeType { get; }
    public abstract IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; }
    public virtual CompilerOperationCapability Capability => CompilerOperationCapability.Bidirectional;
    public virtual int MinimumInputCount => 1;
    public virtual int MaximumInputCount => MinimumInputCount;
    public virtual int InputCount => MinimumInputCount;
    public virtual int MinimumOutputCount => 1;
    public virtual int MaximumOutputCount => 1;
    public virtual bool CanElideUnusedOutputs => true;
    public virtual string? BinaryOperator => TorchSharpForms.FirstOrDefault(static form => form.Kind == CompilerTorchSharpFormKind.Binary)?.Name;
    public virtual string? UnaryOperator => TorchSharpForms.FirstOrDefault(static form => form.Kind == CompilerTorchSharpFormKind.Unary)?.Name;
    public virtual string? TorchSharpMethod => null;
    public virtual IReadOnlyList<string> AttributeNames => Array.Empty<string>();
    public virtual IReadOnlyList<float> FixedTorchSharpArguments => Array.Empty<float>();
    public virtual bool SupportsMultidirectionalBroadcast => false;
    public virtual IReadOnlyList<CompilerElementType?> InputElementTypes => Array.Empty<CompilerElementType?>();
    public virtual IReadOnlyList<CompilerElementType?> GetTorchSharpInputElementTypes(CompilerInvocationExpression invocation)
    {
        return InputElementTypes;
    }

    public virtual bool RejectsNamedTorchSharpArguments(string callName)
    {
        return false;
    }

    public virtual IReadOnlyList<CompilerExpression>? NormalizeNamedTorchSharpArguments(
        string callName,
        InvocationExpressionSyntax invocation,
        Func<ExpressionSyntax, CompilerExpression> scanExpression,
        Func<SyntaxNode, string, CSharpCompilerDiagnosticException> unsupported)
    {
        return null;
    }

    public virtual CompilerElementType? OutputElementType => null;
    public virtual CompilerElementType? GetTorchSharpOutputElementType(CompilerInvocationExpression invocation)
    {
        return OutputElementType;
    }

    public virtual bool TryRewriteTorchSharpModuleCall(
        CompilerTorchSharpChildModuleDescriptor childModule,
        string childName,
        InvocationExpressionSyntax invocation,
        out ExpressionSyntax? rewrittenExpression)
    {
        rewrittenExpression = null;
        return false;
    }

    protected virtual bool AllowsEmptyOptionalInputs => false;
    protected virtual bool AllowsEmptyOptionalOutputs => false;
    public virtual IReadOnlyCollection<string> Constraints =>
    [
        MinimumInputCount == MaximumInputCount
            ? $"Inputs: {MinimumInputCount}; attributes: {string.Join(", ", AttributeNames)}"
            : $"Inputs: {MinimumInputCount}-{MaximumInputCount}; attributes: {string.Join(", ", AttributeNames)}",
        $"TorchSharp forms: {string.Join(", ", TorchSharpForms.Select(static form => form.Name))}",
    ];

    public abstract CompilerOnnxStep CreateNode(
        string name,
        IEnumerable<CompilerValueReference> inputs,
        IEnumerable<CompilerValueReference> outputs,
        IEnumerable<CompilerAttribute>? attributes = null,
        CompilerSourceSpan? span = null);

    public bool Accepts(CompilerOnnxStep operation)
    {
        return Accepts(operation.Node)
            && operation.Inputs.Count >= MinimumInputCount
            && operation.Inputs.Count <= MaximumInputCount
            && operation.Outputs.Count >= MinimumOutputCount
            && operation.Outputs.Count <= MaximumOutputCount
            && (AllowsEmptyOptionalInputs || operation.Inputs.All(static input => !input.IsEmptyOptional))
            && (AllowsEmptyOptionalOutputs || operation.Outputs.All(static output => !output.IsEmptyOptional))
            && operation.Node.Attributes.All(attribute => AttributeNames.Contains(attribute.Name, StringComparer.Ordinal));
    }

    public bool Accepts(OnnxNode node)
    {
        return (NodeType.IsAssignableFrom(node.GetType()) || node.GetType() == typeof(OnnxNode))
            && string.Equals(node.Domain, OnnxDomain, StringComparison.Ordinal)
            && string.Equals(node.OpType, OnnxName, StringComparison.Ordinal)
            && node.Inputs.Count >= MinimumInputCount
            && node.Inputs.Count <= MaximumInputCount
            && node.Outputs.Count >= MinimumOutputCount
            && node.Outputs.Count <= MaximumOutputCount
            && node.Attributes.All(attribute => AttributeNames.Contains(attribute.Name, StringComparer.Ordinal))
            && (AllowsEmptyOptionalOutputs || node.Outputs.All(static output => !string.IsNullOrEmpty(output.Name)));
    }

    public abstract string PrintTorchSharp(CompilerOnnxStep operation);

    public virtual string PrintTorchSharp(
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        return PrintTorchSharp(operation);
    }

    public virtual string? PrintTorchSharpHelper()
    {
        return null;
    }

    public virtual IReadOnlyCollection<string> PrintTorchSharpHelpers()
    {
        var helper = PrintTorchSharpHelper();
        if (helper is null || helper.Length == 0)
        {
            return Array.Empty<string>();
        }

        return [helper];
    }

    internal virtual CompilerOnnxStep PrepareOperationForTorchSharp(CompilerOnnxStep operation) => operation;

    public virtual void PrintOnnx(OnnxGraph graph, CompilerOnnxStep operation)
    {
        graph.AddNode(operation.Node);
    }

    internal virtual void PrintOnnx(
        OnnxGraph graph,
        CompilerOnnxStep operation,
        long? standardOnnxOpsetVersion
    )
    {
        PrintOnnx(graph, operation);
    }

    public virtual bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        return false;
    }

    public virtual bool TryScanOnnxSubgraph(
        CompilerOnnxSubgraphScanContext context,
        out CompilerOnnxStep? operation,
        out int consumedNodeCount)
    {
        operation = null;
        consumedNodeCount = 0;
        return false;
    }

    public virtual CompilerOnnxStep ScanOnnx(OnnxNode node, string name, CompilerSourceSpan? span)
    {
        if (!NodeType.IsAssignableFrom(node.GetType()))
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"ONNX operator '{OnnxDomain}::{OnnxName}' requires generated node type '{NodeType.Name}', but received '{node.GetType().Name}'.");
        }

        return new CompilerOnnxStep(node, Descriptor, span, name);
    }

    public virtual string? ValidateOnnxNode(
        OnnxNode node,
        IReadOnlyDictionary<string, CompilerType> knownTypes)
    {
        return null;
    }

    internal virtual OnnxNode GetNodeForAnalysis(OnnxNode node) => node;

    protected static string? ValidateBroadcast(
        OnnxNode node,
        IReadOnlyDictionary<string, CompilerType> knownTypes
    )
    {
        var shapes = new List<long[]>();
        foreach (var input in node.Inputs)
        {
            if (!knownTypes.TryGetValue(input.Name, out var inputType)
                || inputType is not CompilerTensorType tensorType
                || tensorType.Dimensions is not { } inputDimensions
                || inputDimensions.Any(static dimension => dimension is not CompilerFixedDimension))
            {
                return null;
            }

            var dimensions = inputDimensions
                .OfType<CompilerFixedDimension>()
                .Select(static dimension => dimension.Value)
                .ToArray();
            shapes.Add(dimensions);
        }

        if (shapes.Count < 2)
        {
            return null;
        }

        var rank = shapes.Max(static shape => shape.Length);
        for (var offset = 1; offset <= rank; offset++)
        {
            var nonUnitDimensionCount = shapes
                .Select(shape => offset <= shape.Length ? shape[shape.Length - offset] : 1)
                .Where(static dimension => dimension != 1)
                .Distinct()
                .Take(2)
                .Count();
            if (nonUnitDimensionCount > 1)
            {
                return $"ONNX operator '{node.OpType}' has input shapes that cannot be broadcast together.";
            }
        }

        return null;
    }

    protected static string? ValidateKnownInputElementTypes(
        OnnxNode node,
        IReadOnlyDictionary<string, CompilerType> knownTypes,
        IReadOnlyCollection<CompilerElementType> supportedTypes,
        string unsupportedTypeReason,
        bool requireMatchingTypes = true)
    {
        return ValidateKnownElementTypes(
            node.OpType,
            node.Inputs.Select(static input => input.Name),
            knownTypes,
            supportedTypes,
            unsupportedTypeReason,
            requireMatchingTypes);
    }

    protected static string? ValidateKnownElementTypes(
        string operatorName,
        IEnumerable<string> inputNames,
        IReadOnlyDictionary<string, CompilerType> knownTypes,
        IReadOnlyCollection<CompilerElementType> supportedTypes,
        string unsupportedTypeReason,
        bool requireMatchingTypes = true)
    {
        CompilerElementType? firstInputType = null;
        foreach (var inputName in inputNames)
        {
            if (!knownTypes.TryGetValue(inputName, out var inputType)
                || inputType is not CompilerTensorType tensorType)
            {
                continue;
            }

            if (!supportedTypes.Contains(tensorType.ElementType))
            {
                return $"ONNX {operatorName} with element type '{tensorType.ElementType}' is unsupported: {unsupportedTypeReason}";
            }

            if (requireMatchingTypes && firstInputType is { } firstType && firstType != tensorType.ElementType)
            {
                return $"ONNX {operatorName} requires matching input element types; found '{firstType}' and '{tensorType.ElementType}'.";
            }

            firstInputType ??= tensorType.ElementType;
        }

        return null;
    }

    protected static string? ValidateOutputElementType(
        OnnxNode node,
        IReadOnlyDictionary<string, CompilerType> knownTypes,
        CompilerElementType? expectedOutputType = null)
    {
        if (node.Inputs.Count == 0 || node.Outputs.Count == 0)
        {
            return null;
        }

        var expectedType = expectedOutputType;
        if (expectedType is null
            && knownTypes.TryGetValue(node.Inputs[0].Name, out var inputType)
            && inputType is CompilerTensorType inputTensorType)
        {
            expectedType = inputTensorType.ElementType;
        }

        if (expectedType is null or CompilerElementType.Unknown)
        {
            return null;
        }

        foreach (var output in node.Outputs)
        {
            if (knownTypes.TryGetValue(output.Name, out var outputType)
                && outputType is CompilerTensorType outputTensorType
                && outputTensorType.ElementType != CompilerElementType.Unknown
                && outputTensorType.ElementType != expectedType)
            {
                return expectedOutputType is { } explicitType
                    ? $"ONNX {node.OpType} output element type must be '{explicitType}'."
                    : $"ONNX {node.OpType} output element type must match its input type '{expectedType}'.";
            }
        }

        return null;
    }

    protected static bool IsDefaultCastLikeNode(OnnxNode node)
    {
        return string.Equals(node.Domain, string.Empty, StringComparison.Ordinal)
            && string.Equals(node.OpType, "CastLike", StringComparison.Ordinal)
            && node.Inputs.Count == 2
            && node.Outputs.Count == 1
            && node.Attributes.All(static attribute =>
                (string.Equals(attribute.Name, "saturate", StringComparison.Ordinal)
                    && attribute.GetValue() is long saturate
                    && saturate == 1)
                || (string.Equals(attribute.Name, "round_mode", StringComparison.Ordinal)
                    && attribute.GetValue() is string roundMode
                    && string.Equals(roundMode, "up", StringComparison.Ordinal)));
    }

    protected static string Float(float value)
    {
        return value.ToString("R", CultureInfo.InvariantCulture) + "f";
    }

    protected static CSharpCompilerDiagnosticException Unsupported(CompilerSourceSpan? span, string message)
    {
        return new(CompilerDiagnosticCodes.Unsupported, message, CompilerDiagnosticStage.Emit, span);
    }
}

internal abstract class CompilerOperator<TNode>(CompilerOperatorIdentity identity) : CompilerOperator(identity)
    where TNode : OnnxNode
{
    public sealed override Type NodeType => typeof(TNode);

    public sealed override bool TryScanTorchSharp(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        return TryScanTorchSharpExpression(context, expression);
    }

    protected virtual bool TryScanTorchSharpExpression(
        TorchSharpOperatorScanContext context,
        CompilerExpression expression
    )
    {
        return false;
    }

    public sealed override CompilerOnnxStep CreateNode(
        string name,
        IEnumerable<CompilerValueReference> inputs,
        IEnumerable<CompilerValueReference> outputs,
        IEnumerable<CompilerAttribute>? attributes = null,
        CompilerSourceSpan? span = null)
    {
        var inputEdges = inputs
            .Select(static input => (IOnnxGraphEdge?)new OnnxEdge(input.IsEmptyOptional ? string.Empty : input.Name))
            .ToArray();
        var outputEdges = outputs
            .Select(static output => (IOnnxGraphEdge?)new OnnxEdge(output.IsEmptyOptional ? string.Empty : output.Name))
            .ToArray();
        var onnxAttributes = (attributes ?? Array.Empty<CompilerAttribute>())
            .Select(attribute => OnnxCompilerBackend.CreateOnnxAttribute(attribute, [], null))
            .ToArray();
        TNode node;
        try
        {
            node = CompilerTypedNodeFactory.Create<TNode>(
                name: name,
                opType: OnnxName,
                domain: OnnxDomain,
                inputs: inputEdges,
                outputs: outputEdges,
                onnxAttributes: onnxAttributes
            );
        }
        catch (Exception exception)
        {
            throw Unsupported(
                span,
                $"ONNX operator '{OnnxName}' cannot be constructed from the supplied inputs or attributes: {exception.Message}");
        }

        return new CompilerOnnxStep(node, Descriptor, span, name);
    }

    public sealed override string PrintTorchSharp(CompilerOnnxStep operation)
    {
        if (!TryGetTypedNode(operation.Node, out var typedNode))
        {
            throw Unsupported(operation.Span, $"Operator '{OnnxName}' requires generated node type '{typeof(TNode).Name}'.");
        }

        return PrintTorchSharp(typedNode, operation.Span);
    }

    public sealed override string PrintTorchSharp(
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        if (!TryGetTypedNode(operation.Node, out var typedNode))
        {
            return PrintTorchSharpCompatibility(operation, context);
        }

        return PrintTorchSharp(typedNode, operation, context);
    }

    /// <summary>
    /// Печатает исходную ONNX-форму, если сгенерированный тип изменил бы входы или атрибуты.
    /// Используется для сохранения совместимости со схемами, не представимыми типизированной нодой.
    /// </summary>
    protected virtual string PrintTorchSharpCompatibility(
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        throw Unsupported(
            operation.Span,
            $"Operator '{OnnxName}' requires generated node type '{typeof(TNode).Name}'."
        );
    }

    protected virtual string PrintTorchSharp(
        TNode node,
        CompilerOnnxStep operation,
        CompilerTorchSharpPrintContext context
    )
    {
        return PrintTorchSharp(node, operation.Span);
    }

    internal override OnnxNode GetNodeForAnalysis(OnnxNode node)
    {
        return TryGetTypedNode(node, out var typedNode)
            ? typedNode
            : node;
    }

    internal override CompilerOnnxStep PrepareOperationForTorchSharp(CompilerOnnxStep operation)
    {
        return TryGetTypedNode(operation.Node, out var typedNode)
            && !ReferenceEquals(operation.Node, typedNode)
            && CompilerOnnxStep.HasSameWireForm(operation.Node, typedNode)
            ? new CompilerOnnxStep(typedNode, operation.Descriptor, operation.Span, operation.Name)
            : operation;
    }

    protected bool TryGetTypedNode(
        OnnxNode node,
        [MaybeNullWhen(false), NotNullWhen(true)] out TNode? typedNode
    )
    {
        if (node is TNode existingTypedNode)
        {
            typedNode = existingTypedNode;
            return true;
        }

        try
        {
            typedNode = CompilerTypedNodeFactory.Create<TNode>(
                name: node.Name,
                opType: node.OpType,
                domain: node.Domain,
                inputs: node.Inputs,
                outputs: node.Outputs,
                onnxAttributes: node.Attributes,
                docString: node.DocString
            );
            return true;
        }
        catch (Exception)
        {
            typedNode = null;
            return false;
        }
    }

    protected abstract string PrintTorchSharp(TNode node, CompilerSourceSpan? span);

    public override CompilerOnnxStep ScanOnnx(OnnxNode node, string name, CompilerSourceSpan? span)
    {
        if (node.GetType() != typeof(OnnxNode) && node is not TNode)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"ONNX operator '{OnnxDomain}::{OnnxName}' requires generated node type '{typeof(TNode).Name}', but received '{node.GetType().Name}'.");
        }

        if (node is TNode existingTypedNode)
        {
            return new CompilerOnnxStep(existingTypedNode, Descriptor, span, name);
        }

        TNode typedNode;
        try
        {
            typedNode = CompilerTypedNodeFactory.Create<TNode>(
                name: name,
                opType: node.OpType,
                domain: node.Domain,
                inputs: node.Inputs,
                outputs: node.Outputs,
                onnxAttributes: node.Attributes,
                docString: node.DocString
            );
        }
        catch (Exception exception)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"ONNX operator '{OnnxDomain}::{OnnxName}' cannot be represented as generated node type '{typeof(TNode).Name}': {exception.Message}");
        }

        if (!CompilerOnnxStep.HasSameWireForm(node, typedNode))
        {
            // A generated view may omit nested graph/control-flow payload details. Keep
            // the authoritative wire-form node when projection would change those details.
            return new CompilerOnnxStep(node, Descriptor, span, name);
        }

        return new CompilerOnnxStep(typedNode, Descriptor, span, name);
    }
}
