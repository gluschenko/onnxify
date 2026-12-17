using Onnxify;
using Onnxify.Compiler.Operators.Helpers;

namespace Onnxify.Compiler.Operators;

internal sealed class ReduceSumOperator : CompilerOperator
{
    public override string? PrintTorchSharpHelper()
    {
        return """
            private static global::TorchSharp.torch.Tensor ReduceSum(global::TorchSharp.torch.Tensor input, long[] axes, bool keepDims, bool noopWithEmptyAxes)
            {
                if (axes.Length == 0)
                {
                    if (noopWithEmptyAxes) return input;
                    return keepDims ? torch.sum(input, dim: Enumerable.Range(0, input.shape.Length).Select(static axis => (long)axis).ToArray(), keepdim: true) : torch.sum(input);
                }

                return torch.sum(input, dim: axes, keepdim: keepDims);
            }
            """;
    }

    private static readonly string[] _attributes = ["axes", "keepdims", "noop_with_empty_axes"];

    public ReduceSumOperator() : base(CompilerOperatorIdentity.Onnx("ReduceSum")) { }

    public override Type NodeType => typeof(Onnxify.ReduceSum);
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } =
        [CompilerTorchSharpForm.Call("torch.sum")];
    public override int MinimumInputCount => 1;
    public override int MaximumInputCount => 2;
    public override IReadOnlyList<string> AttributeNames => _attributes;
    protected override bool AllowsEmptyOptionalInputs => true;

    public override CompilerOnnxStep CreateNode(
        string name,
        IEnumerable<CompilerValueReference> inputs,
        IEnumerable<CompilerValueReference> outputs,
        IEnumerable<CompilerAttribute>? attributes = null,
        CompilerSourceSpan? span = null)
    {
        var inputEdges = inputs
            .Select(static value => (IOnnxGraphEdge?)(value.IsEmptyOptional ? null : new OnnxEdge(value.Name)))
            .ToArray();
        var outputEdges = outputs.Select(static value => (IOnnxGraphEdge?)new OnnxEdge(value.Name)).ToArray();
        var onnxAttributes = (attributes ?? [])
            .Select(attribute => OnnxCompilerBackend.CreateOnnxAttribute(attribute, [], null))
            .ToArray();
        var node = CompilerTypedNodeFactory.Create<Onnxify.ReduceSum>(
            name: name,
            opType: OnnxName,
            domain: OnnxDomain,
            inputs: inputEdges,
            outputs: outputEdges,
            onnxAttributes: onnxAttributes
        );
        return new CompilerOnnxStep(node, Descriptor, span, name);
    }

    public override CompilerOnnxStep ScanOnnx(OnnxNode node, string name, CompilerSourceSpan? span)
    {
        if (node.GetType() == typeof(OnnxNode)
            && node.Inputs.Count == 1
            && node.Attributes.Any(static attribute => string.Equals(attribute.Name, "axes", StringComparison.Ordinal)))
        {
            // ReduceSum-13 moved axes from an attribute to an input; preserve the old form.
            return new CompilerOnnxStep(node, Descriptor, span, name);
        }

        if (node is Onnxify.ReduceSum typedNode)
        {
            return new CompilerOnnxStep(typedNode, Descriptor, span, name);
        }

        try
        {
            var typedNodeFromWireForm = CompilerTypedNodeFactory.Create<Onnxify.ReduceSum>(
                name: name,
                opType: node.OpType,
                domain: node.Domain,
                inputs: node.Inputs,
                outputs: node.Outputs,
                onnxAttributes: node.Attributes,
                docString: node.DocString
            );
            if (CompilerOnnxStep.HasSameWireForm(node, typedNodeFromWireForm))
            {
                return new CompilerOnnxStep(typedNodeFromWireForm, Descriptor, span, name);
            }
        }
        catch (Exception)
        {
            // Retain the imported wire form so unsupported schema variants remain inspectable.
        }

        return new CompilerOnnxStep(node, Descriptor, span, name);
    }

    public override string PrintTorchSharp(CompilerOnnxStep operation)
    {
        var node = operation.Node;
        var input = CompilerCSharpNaming.Identifier(node.Inputs[0].Name);
        var keepDims = AttributeValue<long>(node, "keepdims", 1L) != 0;
        if (node.Inputs.Count > 1 && !string.IsNullOrEmpty(node.Inputs[1].Name))
        {
            var axesInput = CompilerCSharpNaming.Identifier(node.Inputs[1].Name);
            var noop = AttributeValue<long>(node, "noop_with_empty_axes", 0L) != 0;
            return $"ReduceSum({input}, {axesInput}.data<long>().ToArray(), {keepDims.ToString().ToLowerInvariant()}, {noop.ToString().ToLowerInvariant()})";
        }

        var axes = AttributeValue<long[]>(node, "axes", []);
        if (axes.Length == 0 && AttributeValue<long>(node, "noop_with_empty_axes", 0L) == 0)
        {
            return $"torch.sum({input}, keepdim: {keepDims.ToString().ToLowerInvariant()})";
        }

        return $"ReduceSum({input}, new long[] {{ {StaticInt64Vector.Format(axes)} }}, {keepDims.ToString().ToLowerInvariant()}, {(AttributeValue<long>(node, "noop_with_empty_axes", 0L) != 0).ToString().ToLowerInvariant()})";
    }

    public override bool TryScanTorchSharp(TorchSharpOperatorScanContext context, CompilerExpression expression)
    {
        if (context.CallName != "torch.sum" || context.Receiver is not null
            || context.Invocation is not { Arguments.Count: >= 1 and <= 3 } invocation)
        {
            return false;
        }

        var input = context.RequireTensorReference(invocation.Arguments[0], OnnxName);
        long[] axes = [];
        if (invocation.Arguments.Count > 1)
        {
            axes = invocation.Arguments[1] is CompilerArrayExpression
                ? StaticInt64Vector.ReadVector(invocation.Arguments[1], context, "ReduceSum axes")
                : [StaticInt64Vector.ReadScalar(invocation.Arguments[1], context, "ReduceSum axis")];
        }

        var keepDims = invocation.Arguments.Count > 2
            && invocation.Arguments[2] is CompilerLiteralExpression { Literal: CompilerBooleanLiteral { Value: true } };
        var axesName = $"__{context.Outputs[0].Name}_axes";
        StaticInt64Vector.AddInitializer(context, axesName, axes);
        context.AddOperation(
            this,
            [input, new CompilerValueReference(axesName)],
            [new CompilerAttribute("keepdims", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, keepDims ? 1 : 0)),
             new CompilerAttribute("noop_with_empty_axes", new CompilerSignedIntegerLiteral(CompilerElementType.Int64, invocation.Arguments.Count > 1 && axes.Length == 0 ? 1 : 0))],
            expression.Span);
        return true;
    }

    private static T AttributeValue<T>(OnnxNode node, string name, T defaultValue)
    {
        var attribute = node.Attributes.FirstOrDefault(attribute => string.Equals(attribute.Name, name, StringComparison.Ordinal));
        var value = attribute?.GetValue();
        return value is T typed ? typed : defaultValue;
    }
}
