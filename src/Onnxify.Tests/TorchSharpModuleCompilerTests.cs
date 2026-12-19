using Onnxify.TorchSharp;
using TorchSharp;
using static TorchSharp.torch;

namespace Onnxify.Tests;

public sealed class TorchSharpModuleCompilerTests
{
    [Fact]
    public void Compile_OnnxModel_RunsByNamedTensorContract()
    {
        var model = CreateIdentityModel();
        var result = TorchSharpModuleCompiler.Compile(model);

        Assert.True(
            result.IsSuccess,
            string.Join(Environment.NewLine, result.Diagnostics.Select(static item => item.Message))
        );
        using var compiled = Assert.IsType<CompiledTorchModule>(result.Value);
        using var input = torch.tensor(
            new float[] { 1f, 2f, 3f, 4f },
            [2L, 2L],
            dtype: ScalarType.Float32
        );
        var outputs = compiled.Forward(
            new Dictionary<string, Tensor>
            {
                ["input"] = input,
            }
        );

        Assert.Equal(["input"], compiled.InputNames);
        Assert.Equal(["output"], compiled.OutputNames);
        using var output = outputs["output"];
        Assert.Equal(new float[] { 1f, 2f, 3f, 4f }, output.data<float>().ToArray());
    }

    [Fact]
    public void Forward_RejectsMissingAndUnexpectedInputNames()
    {
        var result = TorchSharpModuleCompiler.Compile(CreateIdentityModel());
        Assert.True(
            result.IsSuccess,
            string.Join(Environment.NewLine, result.Diagnostics.Select(static item => item.Message))
        );
        using var compiled = Assert.IsType<CompiledTorchModule>(result.Value);
        using var unexpectedInput = torch.empty([1L]);

        var exception = Assert.Throws<ArgumentException>(
            () => compiled.Forward(
                new Dictionary<string, Tensor>(StringComparer.Ordinal)
                {
                    ["wrong"] = unexpectedInput,
                }
            )
        );

        Assert.Contains("Missing: [input]", exception.Message, StringComparison.Ordinal);
        Assert.Contains("Unexpected: [wrong]", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Compile_OnnxModel_SupportsMultipleNamedInputsAndOutputs()
    {
        var model = CreateAddAndIdentityModel();
        var result = TorchSharpModuleCompiler.Compile(model);

        Assert.True(
            result.IsSuccess,
            string.Join(Environment.NewLine, result.Diagnostics.Select(static item => item.Message))
        );
        using var compiled = Assert.IsType<CompiledTorchModule>(result.Value);
        using var left = torch.tensor(
            new float[] { 1f, 2f },
            [2L],
            dtype: ScalarType.Float32
        );
        using var right = torch.tensor(
            new float[] { 3f, 4f },
            [2L],
            dtype: ScalarType.Float32
        );
        var outputs = compiled.Forward(
            new Dictionary<string, Tensor>
            {
                ["left"] = left,
                ["right"] = right,
            }
        );

        Assert.Equal(["left", "right"], compiled.InputNames);
        Assert.Equal(["sum", "copy"], compiled.OutputNames);
        using var sum = outputs["sum"];
        using var copy = outputs["copy"];
        Assert.Equal(new float[] { 4f, 6f }, sum.data<float>().ToArray());
        Assert.Equal(new float[] { 1f, 2f }, copy.data<float>().ToArray());
    }

    private static OnnxModel CreateIdentityModel()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 22 });
        var graph = model.Graph;
        var input = graph.AddInput("input", OnnxTensorType.Create<float>([2L, 2L]));
        var output = graph.AddEdge("output");
        graph.Identity(
            name: "identity",
            options: new IdentityInputOutputOptions
            {
                Input = input,
                Output = output,
            }
        );
        graph.AddOutput("output", OnnxTensorType.Create<float>([2L, 2L]));
        return model;
    }

    private static OnnxModel CreateAddAndIdentityModel()
    {
        var model = OnnxModel.Create(new OnnxModelCreationOptions { Opset = 22 });
        var graph = model.Graph;
        var left = graph.AddInput("left", OnnxTensorType.Create<float>([2L]));
        var right = graph.AddInput("right", OnnxTensorType.Create<float>([2L]));
        var sum = graph.AddEdge("sum");
        graph.Add(
            name: "add",
            options: new AddInputOutputOptions
            {
                A = left,
                B = right,
                C = sum,
            }
        );
        var copy = graph.AddEdge("copy");
        graph.Identity(
            name: "copy_input",
            options: new IdentityInputOutputOptions
            {
                Input = left,
                Output = copy,
            }
        );
        graph.AddOutput("sum", OnnxTensorType.Create<float>([2L]));
        graph.AddOutput("copy", OnnxTensorType.Create<float>([2L]));
        return model;
    }
}
