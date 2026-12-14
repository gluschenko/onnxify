using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Onnxify;
using Onnxify.Compiler;

namespace Onnxify.Compiler.Tests;

public sealed class RepositoryAssetRoundTripTests
{
    public static IEnumerable<object[]> RepositoryModels =>
    [
        ["mobilenet_v2_1.4_224.onnx", 224L, Array.Empty<string>(), Array.Empty<string>()],
        ["yolo26s.onnx", 640L, Array.Empty<string>(), new[] { "GatherElements", "ReduceMax", "Resize", "TopK" }],
        ["gtcrn_simple.onnx", 1L, Array.Empty<string>(), new[] { "BatchNormalization", "ConvTranspose", "GRU", "Pad", "ReduceMean", "ScatterND" }],
    ];

    [Theory]
    [MemberData(nameof(RepositoryModels))]
    public void RepositoryAssetRoundTripsThroughCompiler(
        string fileName,
        long dynamicSpatialDimensionSize,
        string[] expectedUnsupportedOperators,
        string[] expectedOperatorFamilies
    )
    {
        var sourcePath = Path.Combine(AppContext.BaseDirectory, "Assets", fileName);
        Assert.True(File.Exists(sourcePath), $"Missing compiler round-trip fixture '{sourcePath}'.");

        // Source: src/Onnxify.Tests/OnnxModelTests.cs model fixtures. No direct ONNXScript
        // converter test exists for these repository models; parity is checked with ONNX Runtime.
        var original = OnnxModel.FromFile(
            sourcePath,
            new OnnxModelBaseOptions
            {
                NodeTypeResolutionStrategy = NodeTypeResolutionStrategy.PreserveUntyped,
            });

        var imported = Compiler.CreateTreeFromOnnx(sourcePath);

        Assert.True(
            imported.IsSuccess,
            FormatDiagnostics(imported.Diagnostics));
        var tree = Assert.IsType<CompilerComputationTree>(imported.Value);
        var actualUnsupportedOperators = tree.Operations
            .OfType<CompilerOnnxStep>()
            .Where(static operation => operation.Descriptor.Capability == CompilerOperationCapability.Unsupported)
            .Select(static operation => operation.Descriptor.Name)
            .Distinct(StringComparer.Ordinal)
            .OrderBy(static name => name, StringComparer.Ordinal)
            .ToArray();
        var expectedUnsupportedOperatorNames = expectedUnsupportedOperators
            .OrderBy(static name => name, StringComparer.Ordinal);
        Assert.Equal(expectedUnsupportedOperatorNames, actualUnsupportedOperators);
        var importedOperatorNames = tree.Operations
            .OfType<CompilerOnnxStep>()
            .Select(static operation => operation.Node.OpType)
            .ToHashSet(StringComparer.Ordinal);
        Assert.All(expectedOperatorFamilies, operatorName => Assert.Contains(operatorName, importedOperatorNames));

        if (fileName == "mobilenet_v2_1.4_224.onnx")
        {
            var operations = tree.Operations.OfType<CompilerOnnxStep>().ToArray();
            Assert.Equal(100, operations.Length);
            Assert.Equal(52, operations.Count(static operation => operation.Node is global::Onnxify.Conv));
            Assert.Equal(35, operations.Count(static operation => operation.Node is global::Onnxify.Clip));
            Assert.Single(operations, static operation => operation.Node is global::Onnxify.GlobalAveragePool);
        }

        var compiled = global::Onnxify.TorchSharp.TorchSharpModuleCompiler.Compile(tree);
        if (expectedUnsupportedOperators.Length == 0)
        {
            Assert.True(compiled.IsSuccess, FormatDiagnostics(compiled.Diagnostics));
        }
        else
        {
            Assert.False(compiled.IsSuccess, "Unsupported mappings should not generate a partial TorchSharp module.");
            Assert.NotEmpty(compiled.Diagnostics);
        }

        var emitted = Compiler.GenerateOnnx(tree);

        Assert.True(
            emitted.IsSuccess,
            FormatDiagnostics(emitted.Diagnostics));
        var emittedModel = Assert.IsType<OnnxModel>(emitted.Value);
        var inputValues = CreateModelInputs(tree.Inputs, dynamicSpatialDimensionSize);

        var roundTrippedPath = Path.Combine(
            Path.GetTempPath(),
            $"onnxify-compiler-asset-{Guid.NewGuid():N}.onnx");

        try
        {
            emittedModel.Save(roundTrippedPath, overwrite: true);
            var roundTripped = OnnxModel.FromFile(
                roundTrippedPath,
                new OnnxModelBaseOptions
                {
                    NodeTypeResolutionStrategy = NodeTypeResolutionStrategy.PreserveUntyped,
                });

            Assert.Equal(original.Graph.Name, roundTripped.Graph.Name);
            Assert.Equal(
                original.Graph.Inputs.Select(static value => value.Name),
                roundTripped.Graph.Inputs.Select(static value => value.Name));
            Assert.Equal(
                original.Graph.Outputs.Select(static value => value.Name),
                roundTripped.Graph.Outputs.Select(static value => value.Name));
            Assert.Equal(original.Graph.Nodes.Count, roundTripped.Graph.Nodes.Count);
            Assert.Equal(
                original.Graph.Nodes.Select(NodeSignature),
                roundTripped.Graph.Nodes.Select(NodeSignature));
            Assert.Equal(
                original.Graph.Initializers.Select(static initializer => initializer.Name),
                roundTripped.Graph.Initializers.Select(static initializer => initializer.Name));
            Assert.Equal(
                original.Graph.SparseInitializers.Select(static initializer => initializer.Name),
                roundTripped.Graph.SparseInitializers.Select(static initializer => initializer.Name));

            using var session = new global::Microsoft.ML.OnnxRuntime.InferenceSession(roundTrippedPath);
            Assert.NotEmpty(session.InputMetadata);
            Assert.NotEmpty(session.OutputMetadata);
            using var sourceSession = new InferenceSession(sourcePath);
            using var sourceResults = sourceSession.Run(CreateOnnxInputs(inputValues));
            using var roundTrippedResults = session.Run(CreateOnnxInputs(inputValues));
            AssertModelOutputsClose(sourceResults, roundTrippedResults, tree.Outputs);

            if (compiled.IsSuccess)
            {
                using var module = Assert.IsType<global::Onnxify.TorchSharp.CompiledTorchModule>(compiled.Value);
                var torchInputs = CreateTorchInputs(inputValues);
                try
                {
                    var torchOutputs = module.Forward(torchInputs);
                    try
                    {
                        AssertModelOutputsClose(sourceResults, torchOutputs, tree.Outputs);
                    }
                    finally
                    {
                        DisposeTensors(torchOutputs.Values);
                    }
                }
                finally
                {
                    DisposeTensors(torchInputs.Values);
                }
            }
        }
        finally
        {
            if (File.Exists(roundTrippedPath))
            {
                File.Delete(roundTrippedPath);
            }
        }
    }

    [Fact]
    public void QuantizedAlexNetLoadsLargeWeightsFromOriginalOnnxWithoutInliningThem()
    {
        var sourcePath = Path.Combine(AppContext.BaseDirectory, "Assets", "bvlcalexnet-12-qdq.onnx");
        Assert.True(File.Exists(sourcePath), $"Missing compiler round-trip fixture '{sourcePath}'.");
        var originalModel = OnnxModel.FromFile(
            sourcePath,
            new OnnxModelBaseOptions
            {
                NodeTypeResolutionStrategy = NodeTypeResolutionStrategy.PreserveUntyped,
            }
        );
        var imported = Compiler.CreateTreeFromOnnx(originalModel);
        Assert.True(imported.IsSuccess, FormatDiagnostics(imported.Diagnostics));
        var tree = Assert.IsType<CompilerComputationTree>(imported.Value);
        Assert.All(tree.Operations.OfType<CompilerOnnxStep>(), step =>
            Assert.NotEqual(CompilerOperationCapability.Unsupported, step.Descriptor.Capability));

        var generated = Compiler.GenerateSourceCode(tree, new CompilerCSharpGenerationOptions
        {
            Namespace = "Onnxify.GeneratedQuantizedAlexNet",
            ClassName = "GeneratedQuantizedAlexNet",
            ModuleName = "generated-quantized-alexnet",
        });
        Assert.True(generated.IsSuccess, FormatDiagnostics(generated.Diagnostics));
        var generatedFiles = generated.Value
            ?? throw new InvalidOperationException("The compiler reported success without returning generated files.");
        Assert.Single(generatedFiles.OfType<SourceCodeFile>());
        Assert.True(generated.SourceCode().Length < 1_000_000, "Generated C# unexpectedly contains model-sized weight data.");
        Assert.Contains("OnnxModel.FromFile(weightsPath", generated.SourceCode(), StringComparison.Ordinal);

        var moduleCompilation = global::Onnxify.TorchSharp.TorchSharpModuleCompiler.Compile(
            generatedFiles,
            originalModel,
            new global::Onnxify.TorchSharp.TorchSharpModuleCompilationOptions
            {
                ModuleTypeName = "Onnxify.GeneratedQuantizedAlexNet.GeneratedQuantizedAlexNet",
                InputNames = tree.Inputs.Select(static input => input.Name).ToArray(),
                OutputNames = tree.Outputs.Select(static output => output.Name).ToArray(),
            }
        );
        Assert.True(moduleCompilation.IsSuccess, FormatDiagnostics(moduleCompilation.Diagnostics));
        using var module = Assert.IsType<global::Onnxify.TorchSharp.CompiledTorchModule>(moduleCompilation.Value);
        var inputs = CreateModelInputs(tree.Inputs, dynamicSpatialDimensionSize: 224, valueScale: 0.75f);
        var torchInputs = CreateTorchInputs(inputs);
        try
        {
            var actual = module.Forward(torchInputs);
            try
            {
                using var session = new InferenceSession(sourcePath);
                using var expected = session.Run(CreateOnnxInputs(inputs));
                AssertModelOutputsClose(expected, actual, tree.Outputs);
                Assert.Equal(1000, actual[tree.Outputs.Single().Name].data<float>().ToArray().Length);
            }
            finally
            {
                DisposeTensors(actual.Values);
            }
        }
        finally
        {
            DisposeTensors(torchInputs.Values);
        }
    }

    private static List<RepositoryModelInput> CreateModelInputs(
        IReadOnlyList<CompilerValue> inputs,
        long dynamicSpatialDimensionSize,
        float valueScale = 0.01f
    )
    {
        var results = new List<RepositoryModelInput>(inputs.Count);
        for (var inputIndex = 0; inputIndex < inputs.Count; inputIndex++)
        {
            var input = inputs[inputIndex];
            var tensorType = Assert.IsType<CompilerTensorType>(input.Type);
            Assert.Equal(CompilerElementType.Float32, tensorType.ElementType);
            var dimensions = Assert.IsAssignableFrom<IReadOnlyList<CompilerDimension>>(tensorType.Dimensions);
            var shape = dimensions
                .Select((dimension, axis) => dimension is CompilerFixedDimension fixedDimension
                    ? checked((int)fixedDimension.Value)
                    : GetDynamicDimensionSize(axis, dimensions.Count, dynamicSpatialDimensionSize))
                .ToArray();
            var elementCount = checked((int)shape.Aggregate(
                1L,
                static (count, dimension) => checked(count * dimension)
            ));
            var values = Enumerable.Range(0, elementCount)
                .Select(index => (float)(Math.Sin(index * 0.017 + inputIndex) * valueScale))
                .ToArray();
            results.Add(new RepositoryModelInput(input.Name, values, shape));
        }

        return results;
    }

    private static List<NamedOnnxValue> CreateOnnxInputs(IReadOnlyList<RepositoryModelInput> inputs)
    {
        return inputs
            .Select(static input => NamedOnnxValue.CreateFromTensor(
                input.Name,
                new DenseTensor<float>(input.Values, input.Shape)
            ))
            .ToList();
    }

    private static Dictionary<string, global::TorchSharp.torch.Tensor> CreateTorchInputs(
        IReadOnlyList<RepositoryModelInput> inputs
    )
    {
        return inputs.ToDictionary(
            static input => input.Name,
            static input => global::TorchSharp.torch.tensor(
                input.Values,
                input.Shape.Select(static dimension => (long)dimension).ToArray(),
                dtype: global::TorchSharp.torch.ScalarType.Float32
            ),
            StringComparer.Ordinal
        );
    }

    private static void DisposeTensors(IEnumerable<global::TorchSharp.torch.Tensor> tensors)
    {
        foreach (var tensor in tensors)
        {
            tensor.Dispose();
        }
    }

    private static int GetDynamicDimensionSize(int axis, int rank, long spatialDimensionSize)
    {
        return axis switch
        {
            0 => 1,
            2 when rank >= 4 => checked((int)spatialDimensionSize),
            3 when rank >= 4 => checked((int)spatialDimensionSize),
            _ => 1,
        };
    }

    private static void AssertModelOutputsClose(
        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> expected,
        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> actual,
        IReadOnlyList<CompilerValue> outputDefinitions
    )
    {
        AssertModelOutputsClose(
            expected,
            outputDefinitions,
            outputName =>
            {
                var tensor = actual.Single(value => value.Name == outputName).AsTensor<float>();
                return new RepositoryModelOutput(tensor.ToArray(), tensor.Dimensions.ToArray());
            }
        );
    }

    private static void AssertModelOutputsClose(
        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> expected,
        IReadOnlyDictionary<string, global::TorchSharp.torch.Tensor> actual,
        IReadOnlyList<CompilerValue> outputDefinitions
    )
    {
        AssertModelOutputsClose(
            expected,
            outputDefinitions,
            outputName =>
            {
                var tensor = actual[outputName];
                var dimensions = tensor.shape
                    .Select(static dimension => checked((int)dimension))
                    .ToArray();
                return new RepositoryModelOutput(tensor.data<float>().ToArray(), dimensions);
            }
        );
    }

    private static void AssertModelOutputsClose(
        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> expected,
        IReadOnlyList<CompilerValue> outputDefinitions,
        Func<string, RepositoryModelOutput> actualOutput
    )
    {
        foreach (var outputDefinition in outputDefinitions)
        {
            var expectedTensor = expected.Single(value => value.Name == outputDefinition.Name).AsTensor<float>();
            var output = actualOutput(outputDefinition.Name);
            Assert.Equal(expectedTensor.Dimensions.ToArray(), output.Shape);
            AssertOutputsClose(expectedTensor.ToArray(), output.Values);
        }
    }

    private static string NodeSignature(OnnxNode node)
    {
        var attributes = node.Attributes
            .OrderBy(static attribute => attribute.Name, StringComparer.Ordinal)
            .Select(static attribute => attribute.Name);

        return string.Join(
            "|",
            node.Name,
            node.Domain,
            node.OpType,
            string.Join(",", node.Inputs.Select(static input => input.Name)),
            string.Join(",", node.Outputs.Select(static output => output.Name)),
            string.Join(",", attributes));
    }

    private static string FormatDiagnostics(IReadOnlyList<CompilerDiagnostic> diagnostics)
    {
        return string.Join(
            Environment.NewLine,
            diagnostics.Select(static diagnostic =>
                $"{diagnostic.Severity} {diagnostic.Code}: {diagnostic.Message}"));
    }

    private static void AssertOutputsClose(IReadOnlyList<float> expected, IReadOnlyList<float> actual)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (var index = 0; index < expected.Count; index++)
        {
            var tolerance = 0.001f + Math.Abs(expected[index]) * 0.0001f;
            Assert.True(
                Math.Abs(expected[index] - actual[index]) <= tolerance,
                $"Output element {index} differed: expected {expected[index]}, got {actual[index]}, tolerance {tolerance}.");
        }
    }

    private sealed record RepositoryModelInput(string Name, float[] Values, int[] Shape);

    private sealed record RepositoryModelOutput(float[] Values, int[] Shape);
}
