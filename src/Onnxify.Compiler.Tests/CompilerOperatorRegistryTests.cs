using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Onnxify.Compiler;
using Onnxify.Compiler.Operators;

namespace Onnxify.Compiler.Tests;

public sealed class CompilerOperatorRegistryTests
{
    [Fact]
    public void BuildOnnxIndexRejectsDuplicateIdentities()
    {
        var operators = new CompilerOperator[] { new RegistryTestOperator("Add", "torch.add"), new RegistryTestOperator("Add", "torch.add_alias") };

        var exception = Assert.Throws<InvalidOperationException>(() => CompilerOperatorRegistry.BuildOnnxIndex(operators));

        Assert.Contains("Duplicate compiler operator ONNX identity", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void BuildFormIndexRejectsDuplicateCallForms()
    {
        var operators = new CompilerOperator[] { new RegistryTestOperator("Add", "torch.add"), new RegistryTestOperator("Mul", "torch.add") };

        var exception = Assert.Throws<InvalidOperationException>(() =>
            CompilerOperatorRegistry.BuildFormIndex(operators, CompilerTorchSharpFormKind.Call));

        Assert.Contains("Duplicate compiler operator Call 'torch.add'", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TorchSharpLinearModuleCallIsRewrittenByGemmOperator()
    {
        var childModule = new CompilerTorchSharpChildModuleDescriptor(
            name: "linear",
            typeName: "TorchSharp.torch.nn.Linear");
        var invocation = Assert.IsType<InvocationExpressionSyntax>(SyntaxFactory.ParseExpression("linear.forward(input)"));

        var rewritten = CompilerOperatorRegistry.TryRewriteTorchSharpModuleCall(
            childModule: childModule,
            childName: "linear",
            invocation: invocation,
            rewrittenExpression: out var expression);

        Assert.True(rewritten);
        Assert.Equal("torch.matmul(input, linear.__oxy_W)", expression?.NormalizeWhitespace().ToFullString());
    }

    [Fact]
    public void TorchSharpEmbeddingModuleCallIsRewrittenByGatherOperator()
    {
        var childModule = new CompilerTorchSharpChildModuleDescriptor(
            name: "embedding",
            typeName: "TorchSharp.torch.nn.Embedding");
        var invocation = Assert.IsType<InvocationExpressionSyntax>(SyntaxFactory.ParseExpression("embedding.forward(indices)"));

        var rewritten = CompilerOperatorRegistry.TryRewriteTorchSharpModuleCall(
            childModule: childModule,
            childName: "embedding",
            invocation: invocation,
            rewrittenExpression: out var expression);

        Assert.True(rewritten);
        Assert.Equal("embedding.weight.index_select(0, indices)", expression?.NormalizeWhitespace().ToFullString());
    }

    [Fact]
    public void TorchSharpLstmModuleCallIsRewrittenByLstmOperator()
    {
        var module = new CompilerTorchSharpModuleDescriptor(
            assemblyPath: "fixture.dll",
            typeName: "TorchSharp.torch.nn.LSTM",
            stateMembers:
            [
                new CompilerTorchSharpStateMemberDescriptor(
                    name: "_hidden_size",
                    kind: CompilerStateMemberKind.Parameter,
                    type: new CompilerScalarType(CompilerElementType.Int64),
                    value: new CompilerSignedIntegerLiteral(CompilerElementType.Int64, 5)),
                new CompilerTorchSharpStateMemberDescriptor(
                    name: "_num_layers",
                    kind: CompilerStateMemberKind.Parameter,
                    type: new CompilerScalarType(CompilerElementType.Int64),
                    value: new CompilerSignedIntegerLiteral(CompilerElementType.Int64, 1)),
                new CompilerTorchSharpStateMemberDescriptor(
                    name: "_bidirectional",
                    kind: CompilerStateMemberKind.Buffer,
                    type: new CompilerScalarType(CompilerElementType.Boolean),
                    value: new CompilerBooleanLiteral(true)),
                new CompilerTorchSharpStateMemberDescriptor(
                    name: "_batch_first",
                    kind: CompilerStateMemberKind.Buffer,
                    type: new CompilerScalarType(CompilerElementType.Boolean),
                    value: new CompilerBooleanLiteral(true)),
            ]);
        var childModule = new CompilerTorchSharpChildModuleDescriptor(
            name: "lstm",
            typeName: "TorchSharp.torch.nn.LSTM",
            blockName: null,
            module: module);
        var invocation = Assert.IsType<InvocationExpressionSyntax>(SyntaxFactory.ParseExpression("lstm.forward(input)"));

        var rewritten = CompilerOperatorRegistry.TryRewriteTorchSharpModuleCall(
            childModule: childModule,
            childName: "lstm",
            invocation: invocation,
            rewrittenExpression: out var expression);

        Assert.True(rewritten);
        Assert.Equal(
            "torch.nn.functional.lstm_batch_first(input, lstm.__oxy_W, lstm.__oxy_R, lstm.__oxy_B, 5, \"bidirectional\", 0)",
            expression?.NormalizeWhitespace().ToFullString());
    }

    private sealed class RegistryTestOperator(string name, string form) : CompilerOperator<Onnxify.Add>(CompilerOperatorIdentity.Onnx(name))
    {
        public override IReadOnlyCollection<CompilerTorchSharpForm> TorchSharpForms { get; } = [CompilerTorchSharpForm.Call(form)];
        protected override string PrintTorchSharp(Onnxify.Add node, CompilerSourceSpan? span)
        {
            return node.Name;
        }
    }
}
