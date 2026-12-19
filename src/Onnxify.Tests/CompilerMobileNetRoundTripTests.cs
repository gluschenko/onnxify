using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Onnxify.Compiler;

namespace Onnxify.Tests;

public sealed class CompilerMobileNetRoundTripTests
{
    [Fact]
    public void MobileNetAsset_RoundTripsThroughCompilerTorchSharpAndOnnxRuntime()
    {
        // Runtime semantics are covered by ONNX Runtime Clip, Conv, and GlobalAveragePool provider tests.
        // The source model is the repository fixture src/Onnxify.Tests/Assets/mobilenet_v2_1.4_224.onnx.
        var sourcePath = Path.Combine(
            AppContext.BaseDirectory,
            "Assets",
            "mobilenet_v2_1.4_224.onnx"
        );
        Assert.True(File.Exists(sourcePath), $"Missing MobileNet fixture '{sourcePath}'.");

        var imported = global::Onnxify.Compiler.Compiler.CreateTreeFromOnnx(sourcePath);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var tree = Assert.IsType<CompilerComputationTree>(imported.Value);
        var nodes = tree.Operations.OfType<CompilerOnnxStep>().ToArray();
        Assert.Equal(100, nodes.Length);
        Assert.Equal(52, nodes.Count(static step => step.Node is global::Onnxify.Conv));
        Assert.Equal(35, nodes.Count(static step => step.Node is global::Onnxify.Clip));
        Assert.Single(nodes, static step => step.Node is global::Onnxify.GlobalAveragePool);
        Assert.All(
            nodes,
            static step => Assert.NotEqual(CompilerOperationCapability.Unsupported, step.Descriptor.Capability)
        );

        var exported = global::Onnxify.Compiler.Compiler.GenerateOnnx(tree);
        Assert.True(exported.IsSuccess, FormatDiagnostics(exported.Diagnostics));
        Assert.NotNull(exported.Value);
        var roundTrippedPath = Path.Combine(
            Path.GetTempPath(),
            $"onnxify-tests-mobilenet-{Guid.NewGuid():N}.onnx"
        );

        try
        {
            exported.Value.Save(roundTrippedPath, overwrite: true);
            var generationOptions = new CompilerCSharpGenerationOptions
            {
                Namespace = "Onnxify.Tests.GeneratedMobileNet",
                ClassName = "GeneratedMobileNetModule",
                ModuleName = "generated-mobilenet",
            };
            var generated = global::Onnxify.Compiler.Compiler.GenerateSourceCode(
                tree: tree,
                options: generationOptions
            );
            Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
            Assert.NotNull(generated.Value);
            Assert.Contains("torch.nn.functional.conv2d", generated.SourceCode(), StringComparison.Ordinal);
            Assert.Contains(".clamp(", generated.SourceCode(), StringComparison.Ordinal);
            Assert.Contains("torch.nn.functional.adaptive_avg_pool2d", generated.SourceCode(), StringComparison.Ordinal);

            using var weights = new MemoryStream(File.ReadAllBytes(sourcePath));
            var compiled = global::Onnxify.TorchSharp.TorchSharpModuleCompiler.Compile(
                generatedArtifacts: generated.Value,
                weights: weights,
                moduleTypeName: "Onnxify.Tests.GeneratedMobileNet.GeneratedMobileNetModule"
            );
            Assert.True(compiled.IsSuccess, FormatDiagnostics(compiled.Diagnostics));
            Assert.True(weights.CanRead, "The compiler must leave the caller-owned weights stream open.");
            using var module = Assert.IsType<global::Onnxify.TorchSharp.CompiledTorchModule>(compiled.Value);
            var values = Enumerable.Range(0, 3 * 224 * 224)
                .Select(static index => (float)(Math.Sin(index * 0.017) * 0.75))
                .ToArray();
            using var input = global::TorchSharp.torch.tensor(
                values,
                [1L, 3L, 224L, 224L],
                dtype: global::TorchSharp.torch.ScalarType.Float32
            );
            var namedOutputs = module.Forward(
                new Dictionary<string, global::TorchSharp.torch.Tensor>
                {
                    [tree.Inputs.Single().Name] = input,
                }
            );
            using var torchTensor = namedOutputs[tree.Outputs.Single().Name];
            var torchOutput = torchTensor.data<float>().ToArray();
            var originalOutput = ExecuteOnnx(sourcePath, values);
            var exportedOutput = ExecuteOnnx(roundTrippedPath, values);

            Assert.Equal(1001, torchOutput.Length);
            AssertOutputsClose(originalOutput, torchOutput);
            AssertOutputsClose(originalOutput, exportedOutput);
        }
        finally
        {
            if (File.Exists(roundTrippedPath))
            {
                File.Delete(roundTrippedPath);
            }
        }
    }

    private static string FormatDiagnostics(IReadOnlyList<CompilerDiagnostic> diagnostics)
    {
        return string.Join(
            Environment.NewLine,
            diagnostics.Select(static diagnostic =>
                $"{diagnostic.Severity} {diagnostic.Code}: {diagnostic.Message}"
            )
        );
    }

    private static float[] ExecuteOnnx(string modelPath, float[] inputValues)
    {
        using var session = new InferenceSession(modelPath);
        using var results = session.Run(
        [
            NamedOnnxValue.CreateFromTensor(
                "pixel_values",
                new DenseTensor<float>(inputValues, [1, 3, 224, 224])
            ),
        ]
        );
        return results.Single().AsTensor<float>().ToArray();
    }

    private static void AssertOutputsClose(IReadOnlyList<float> expected, IReadOnlyList<float> actual)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (var index = 0; index < expected.Count; index++)
        {
            var tolerance = 0.001f + Math.Abs(expected[index]) * 0.0001f;
            Assert.True(
                Math.Abs(expected[index] - actual[index]) <= tolerance,
                $"Output element {index} differed: expected {expected[index]}, got {actual[index]}, tolerance {tolerance}."
            );
        }
    }
}
