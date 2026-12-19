using Onnxify;

namespace Onnxify.Tests;

public sealed class OnnxNodeFactoryTests
{
    [Fact]
    public void CreatePreservesNodeMetadataAndOrderedEdges()
    {
        var source = new OnnxNode(
            name: "sum",
            opType: "Add",
            domain: string.Empty,
            docString: "addition node",
            inputs: [new OnnxEdge("left"), new OnnxEdge("right")],
            outputs: [new OnnxEdge("result")],
            attributes: []
        );

        var typed = OnnxNodeFactory.Create<Add>(source);

        Assert.Equal("sum", typed.Name);
        Assert.Equal("addition node", typed.DocString);
        Assert.Equal(["left", "right"], typed.Inputs.Select(static edge => edge.Name));
        Assert.Equal(["result"], typed.Outputs.Select(static edge => edge.Name));
    }

    [Fact]
    public void CreatePreservesMissingOptionalInputsAndDefaultAttributes()
    {
        var source = new OnnxNode(
            name: "sum_reduction",
            opType: "ReduceSum",
            domain: string.Empty,
            docString: string.Empty,
            inputs: [new OnnxEdge("data"), new OnnxEdge(string.Empty)],
            outputs: [new OnnxEdge("reduced")],
            attributes: []
        );

        var typed = OnnxNodeFactory.Create<ReduceSum>(source);

        Assert.Equal("data", typed.Data.Name);
        Assert.Null(typed.Axes);
        Assert.Equal("reduced", typed.Reduced.Name);
        Assert.Null(typed.Keepdims);
        Assert.Null(typed.NoopWithEmptyAxes);
        Assert.Empty(typed.Attributes);
    }

    [Fact]
    public void CreateMapsVariadicInputsAndRequiredAttributes()
    {
        var source = new OnnxNode(
            name: "concatenate",
            opType: "Concat",
            domain: string.Empty,
            docString: string.Empty,
            inputs: [new OnnxEdge("first"), new OnnxEdge("second")],
            outputs: [new OnnxEdge("combined")],
            attributes: [new OnnxAttribute<long>("axis", 1L)]
        );

        var typed = OnnxNodeFactory.Create<Concat>(source);

        Assert.Equal(["first", "second"], typed.In.Select(static edge => edge.Name));
        Assert.Equal(1L, typed.Axis);
        Assert.Equal("combined", typed.ConcatResult.Name);
    }

    [Fact]
    public void CreateRejectsMismatchedOperatorTypeAndDomain()
    {
        var wrongOperator = CreateReluNode(domain: string.Empty);
        var wrongDomain = CreateAddNode(domain: "com.microsoft");

        Assert.Throws<InvalidOperationException>(() => OnnxNodeFactory.Create<Add>(wrongOperator));
        Assert.Throws<InvalidOperationException>(() => OnnxNodeFactory.Create<Add>(wrongDomain));
    }

    [Fact]
    public void CreateRejectsGenericNodeTarget()
    {
        var source = CreateAddNode(domain: string.Empty);

        Assert.Throws<InvalidOperationException>(() => OnnxNodeFactory.Create<OnnxNode>(source));
    }

    [Fact]
    public void CreateRejectsUnsupportedTargetType()
    {
        var source = CreateAddNode(domain: string.Empty);

        Assert.Throws<InvalidOperationException>(() => OnnxNodeFactory.Create<CustomNode>(source));
    }

    [Fact]
    public void CreateRejectsMissingRequiredInput()
    {
        var source = new OnnxNode(
            name: "sum",
            opType: "Add",
            domain: string.Empty,
            docString: string.Empty,
            inputs: [new OnnxEdge("left")],
            outputs: [new OnnxEdge("result")],
            attributes: []
        );

        Assert.Throws<InvalidOperationException>(() => OnnxNodeFactory.Create<Add>(source));
    }

    [Fact]
    public void IsStructureCompatibleWithOpsetDetectsStructuralSchemaChanges()
    {
        Assert.False(OnnxNodeFactory.IsStructureCompatibleWithOpset(typeof(Pad), 17));
        Assert.True(OnnxNodeFactory.IsStructureCompatibleWithOpset(typeof(Pad), 18));
    }

    private static OnnxNode CreateAddNode(string domain)
    {
        return new OnnxNode(
            name: "sum",
            opType: "Add",
            domain: domain,
            docString: string.Empty,
            inputs: [new OnnxEdge("left"), new OnnxEdge("right")],
            outputs: [new OnnxEdge("result")],
            attributes: []
        );
    }

    private static OnnxNode CreateReluNode(string domain)
    {
        return new OnnxNode(
            name: "relu",
            opType: "Relu",
            domain: domain,
            docString: string.Empty,
            inputs: [new OnnxEdge("input")],
            outputs: [new OnnxEdge("output")],
            attributes: []
        );
    }

    private sealed class CustomNode : OnnxNode
    {
        public CustomNode() : base(
            name: "custom",
            opType: "Custom",
            domain: "com.example",
            docString: string.Empty,
            inputs: [],
            outputs: [],
            attributes: []
        )
        { }
    }
}
