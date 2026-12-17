using Onnxify;

namespace Onnxify.Compiler.Operators;

/// <summary>Imports ONNX If subgraphs as lazy C# TorchSharp branches.</summary>
internal sealed class IfOperator() : CompilerOperator<Onnxify.If>(CompilerOperatorIdentity.Onnx("If"))
{
    public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [];
    public override CompilerOperationCapability Capability => CompilerOperationCapability.ImportOnly;
    public override int MinimumInputCount => 1;
    public override int MaximumInputCount => 1;
    public override int MinimumOutputCount => 1;
    public override int MaximumOutputCount => int.MaxValue;
    public override bool CanElideUnusedOutputs => false;
    public override IReadOnlyList<string> AttributeNames { get; } = ["then_branch", "else_branch"];

    protected override string PrintTorchSharp(Onnxify.If node, CompilerSourceSpan? span)
    {
        var condition = CompilerCSharpNaming.Identifier(node.Inputs[0].Name);
        var thenGraph = GetBranch(node, "then_branch", span);
        var elseGraph = GetBranch(node, "else_branch", span);
        var thenExpression = CompilerOnnxGraphCSharpPrinter.PrintTensorArray(thenGraph, span);
        var elseExpression = CompilerOnnxGraphCSharpPrinter.PrintTensorArray(elseGraph, span);
        var conditional = $"({condition}.item<bool>() ? {thenExpression} : {elseExpression})";
        return node.Outputs.Count == 1 ? $"{conditional}[0]" : conditional;
    }

    private static OnnxGraph GetBranch(OnnxNode node, string name, CompilerSourceSpan? span)
    {
        if (node.Attributes.FirstOrDefault(attribute => string.Equals(attribute.Name, name, StringComparison.Ordinal))?.GetValue() is OnnxGraph graph)
        {
            return graph;
        }

        throw Unsupported(span, $"ONNX If requires a graph-valued '{name}' attribute.");
    }
}
