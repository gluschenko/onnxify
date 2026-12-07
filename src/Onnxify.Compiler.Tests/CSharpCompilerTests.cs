using Onnxify.Compiler;
using Onnxify.TorchSharp;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using System.Runtime.Loader;

namespace Onnxify.Compiler.Tests;

public sealed class CSharpCompilerTests
{
    [Fact]
    public void StaticModuleTensorAttributesProvideNamedInputAndOutputContracts()
    {
        var source = new CSharpTorchSharpSource(
            """
            [global::Onnxify.TorchSharp.ModuleInput("right", global::TorchSharp.torch.ScalarType.Float64, "batch")]
            [global::Onnxify.TorchSharp.ModuleInput("left", global::TorchSharp.torch.ScalarType.Int32, "batch")]
            [global::Onnxify.TorchSharp.ModuleOutput("result", global::TorchSharp.torch.ScalarType.Int32, "batch")]
            public sealed class AnnotatedModule
            {
                public global::TorchSharp.torch.Tensor forward(
                    global::TorchSharp.torch.Tensor left,
                    global::TorchSharp.torch.Tensor right) => left;
            }
            """);

        var result = Compiler.CreateTreeFromTorchSharp(source);

        Assert.True(result.IsSuccess, string.Join(Environment.NewLine, result.Diagnostics.Select(static diagnostic => diagnostic.Message)));
        var tree = result.Value!;
        Assert.Equal(["left", "right"], tree.Inputs.Select(static input => input.Name));
        Assert.Equal(CompilerElementType.Int32, Assert.IsType<CompilerTensorType>(tree.Inputs[0].Type).ElementType);
        Assert.Equal(CompilerElementType.Float64, Assert.IsType<CompilerTensorType>(tree.Inputs[1].Type).ElementType);
        Assert.Equal("result", Assert.Single(tree.Outputs).Name);
        Assert.Equal(CompilerElementType.Int32, Assert.IsType<CompilerTensorType>(tree.Outputs[0].Type).ElementType);
        Assert.Equal("batch", Assert.IsType<CompilerSymbolicDimension>(Assert.Single(
            Assert.IsType<CompilerTensorType>(tree.Inputs[0].Type).Dimensions!)).Name);
    }

    [Fact]
    public void GeneratedModuleIncludesTypedTensorContractAttributes()
    {
        var source = CompilerTestSource.WithTensorInputs(
            """
            public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
            {
                return torch.nn.functional.relu(input);
            }
            """,
            CompilerTestSource.Float32("input"));
        var imported = Compiler.CreateTreeFromTorchSharp(source);
        Assert.True(imported.IsSuccess, string.Join(Environment.NewLine, imported.Diagnostics.Select(static diagnostic => diagnostic.Message)));

        var generated = Compiler.GenerateSourceCode(imported.Value!, new CompilerCSharpGenerationOptions
        {
            Namespace = "Onnxify.GeneratedContracts",
            ClassName = "GeneratedContracts",
        });
        Assert.True(generated.IsSuccess, string.Join(Environment.NewLine, generated.Diagnostics.Select(static diagnostic => diagnostic.Message)));
        var generatedText = generated.SourceCode();

        Assert.Contains("ModuleInputAttribute(\"input\", global::TorchSharp.torch.ScalarType.Float32)", generatedText);
        Assert.Contains("ModuleOutputAttribute(\"output\", global::TorchSharp.torch.ScalarType.Float32)", generatedText);
        Assert.DoesNotContain(CSharpSyntaxTree.ParseText(generatedText).GetDiagnostics(), static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error);
    }

    [Fact]
    public void SourceTextIsScannedIntoImmutableSyntaxRepresentation()
    {
        var source = new CSharpTorchSharpSource(
            """
            public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
            {
                var values = new[] { 1, 2 };
                var selected = values[0];
                if (true)
                {
                    selected = selected + 1;
                }
                foreach (var item in values)
                {
                    selected = selected + item;
                }
                return input;
            }
            """);

        var first = Compiler.CreateTreeFromTorchSharp(source);
        var second = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(source.SourceText));

        Assert.True(first.IsSuccess, string.Join(Environment.NewLine, first.Diagnostics.Select(x => x.Message)));
        Assert.True(second.IsSuccess, string.Join(Environment.NewLine, second.Diagnostics.Select(x => x.Message)));
        Assert.Equal(first.Value, second.Value);
        Assert.NotNull(first.Value!.SyntaxBody);
        Assert.Equal(2, first.Value.IntermediateValues.Count);
        Assert.Contains(first.Value.SyntaxBody!.Statements, x => x is CompilerStaticIfStatement);
        Assert.Contains(first.Value.SyntaxBody.Statements, x => x is CompilerStaticForeachStatement);
    }

    [Fact]
    public void RuntimeIfForWhileBreakAndContinueAreRetainedInGeneratedCSharp()
    {
        var source = new CSharpTorchSharpSource(
            """
            public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
            {
                var index = 0;
                var output = input;
                while (index < 4)
                {
                    if (index == 1)
                    {
                        index++;
                        continue;
                    }
                    output = output + 1f;
                    if (index > 3) break;
                    index++;
                }
                for (var step = 0; step < 2; step++)
                {
                    output = output + input;
                }
                return output;
            }
            """);

        var imported = Compiler.CreateTreeFromTorchSharp(source);
        Assert.True(imported.IsSuccess, string.Join(Environment.NewLine, imported.Diagnostics.Select(x => x.Message)));
        Assert.NotNull(imported.Value!.SyntaxBody);

        var generated = Compiler.GenerateSourceCode(imported.Value, new CompilerCSharpGenerationOptions
        {
            Namespace = "Onnxify.GeneratedControlFlow",
            ClassName = "GeneratedControlFlow",
            ModuleName = "generated-control-flow",
        });
        Assert.True(generated.IsSuccess, string.Join(Environment.NewLine, generated.Diagnostics.Select(x => x.Message)));
        var output = generated.SourceCode();
        Assert.Contains("while ((index < 4))", output);
        Assert.Contains("if ((index == 1))", output);
        Assert.Contains("continue;", output);
        Assert.Contains("break;", output);
        Assert.Contains("for (var step = 0; (step < 2); step++)", output);
        Assert.DoesNotContain(CSharpSyntaxTree.ParseText(output).GetDiagnostics(), x => x.Severity == DiagnosticSeverity.Error);

        var references = ((string?)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES"))!
            .Split(Path.PathSeparator)
            .Select(static path => MetadataReference.CreateFromFile(path))
            .Append(MetadataReference.CreateFromFile(typeof(global::TorchSharp.torch.Tensor).Assembly.Location));
        var compilation = CSharpCompilation.Create(
            $"ControlFlow{Guid.NewGuid():N}",
            [CSharpSyntaxTree.ParseText(output)],
            references,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emitted = compilation.Emit(assemblyBytes);
        Assert.True(emitted.Success, string.Join(Environment.NewLine,
            emitted.Diagnostics.Where(x => x.Severity == DiagnosticSeverity.Error)) + Environment.NewLine + output);
        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetTypes().Single(x => x.Name == "GeneratedControlFlow");
        using var module = (IDisposable)Activator.CreateInstance(moduleType, "generated-control-flow")!;
        using var input = global::TorchSharp.torch.tensor(new float[] { 2f }, [1L]);
        using var result = (global::TorchSharp.torch.Tensor)moduleType.GetMethod("forward")!.Invoke(module, [input])!;
        Assert.Equal([9f], result.data<float>().ToArray());
    }

    [Fact]
    public void ExplicitLocalTypesAndRefOutArgumentsSurviveCompilerRoundtrip()
    {
        var source = new CSharpTorchSharpSource(
            """
            public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
            {
                System.IntPtr outputHandle;
                NativeMethods.Create(input.Handle, out outputHandle);
                return input;
            }
            """);

        var imported = Compiler.CreateTreeFromTorchSharp(source);
        Assert.True(imported.IsSuccess, string.Join(Environment.NewLine, imported.Diagnostics.Select(x => x.Message)));

        var generated = Compiler.GenerateSourceCode(imported.Value!);
        Assert.True(generated.IsSuccess, string.Join(Environment.NewLine, generated.Diagnostics.Select(x => x.Message)));
        Assert.Contains("System.IntPtr outputHandle;", generated.SourceCode());
        Assert.Contains("out outputHandle", generated.SourceCode());
    }

    [Fact]
    public void TorchSharpLstmForwardRetainsRuntimeControlFlow()
    {
        using var module = global::TorchSharp.torch.nn.LSTM(
            4,
            5,
            numLayers: 1,
            bidirectional: true,
            batchFirst: true);
        var source = TorchSharpCompilerAdapter.CreateSource(module);

        var outputType = Assert.IsType<CompilerTupleType>(Assert.Single(source.Module!.Outputs).Type);
        Assert.Equal(3, outputType.ElementTypes.Count);
        Assert.Contains(source.Module.Inputs, input => input.Type is CompilerNullableType
        {
            UnderlyingType: CompilerTupleType,
        });

        var imported = Compiler.CreateTreeFromTorchSharp(source);

        Assert.True(imported.IsSuccess, string.Join(Environment.NewLine,
            imported.Diagnostics.Select(x => $"{x.Code}: {x.Message}")));
        Assert.NotNull(imported.Value!.SyntaxBody);
        Assert.Contains(FlattenStatements(imported.Value.SyntaxBody!), statement =>
            statement is CompilerRuntimeIfStatement or CompilerRuntimeLoopStatement);
        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, string.Join(Environment.NewLine, generated.Diagnostics.Select(x => x.Message)));
        Assert.Contains("(global::TorchSharp.torch.Tensor, global::TorchSharp.torch.Tensor)? h0_c0", generated.SourceCode());
    }

    private static IEnumerable<CompilerStatement> FlattenStatements(CompilerStatement statement)
    {
        yield return statement;
        switch (statement)
        {
            case CompilerBlockStatement block:
                foreach (var child in block.Statements.SelectMany(FlattenStatements)) yield return child;
                break;
            case CompilerRuntimeIfStatement conditional:
                foreach (var child in FlattenStatements(conditional.WhenTrue)) yield return child;
                if (conditional.WhenFalse is not null)
                {
                    foreach (var child in FlattenStatements(conditional.WhenFalse)) yield return child;
                }
                break;
            case CompilerRuntimeLoopStatement loop:
                foreach (var child in FlattenStatements(loop.Body)) yield return child;
                break;
        }
    }

    [Fact]
    public void BackendGeneratesTorchSharpSourceFromSyntaxTree()
    {
        var treeResult = Compiler.CreateTreeFromTorchSharp(
            CompilerTestSource.WithTensorInputs(
                "public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input) { return input + 1f; }",
                CompilerTestSource.Float32("input")));

        Assert.True(treeResult.IsSuccess);
        Assert.Equal("Add", Assert.IsType<CompilerOnnxStep>(Assert.Single(treeResult.Value!.Operations)).Descriptor.Name);
        var generated = Compiler.GenerateSourceCode(
            treeResult.Value,
            new CompilerCSharpGenerationOptions
            {
                Namespace = "Generated.Tests",
                ClassName = "IdentityLikeModule",
                ModuleName = "IdentityLikeModule",
            });

        Assert.True(generated.IsSuccess, string.Join(Environment.NewLine, generated.Diagnostics.Select(x => x.Message)));
        Assert.Contains("torch.nn.Module", generated.SourceCode());
        Assert.Contains("public override", generated.SourceCode());
        Assert.Contains(" + ", generated.SourceCode());
    }

    [Fact]
    public void TorchSharpReluLowersThroughSharedMappingToOnnx()
    {
        // Source: third_party/onnxscript/tests/function_libs/torch_lib/ops_test_data.py (nn.functional.relu).
        // Runtime semantics: third_party/onnxruntime/onnxruntime/test/providers/cpu/activation/activation_op_test.cc (Relu).
        var imported = Compiler.CreateTreeFromTorchSharp(
            CompilerTestSource.WithTensorInputs(
                "return torch.nn.functional.relu(input);",
                CompilerTestSource.Float32("input")));

        Assert.True(imported.IsSuccess, string.Join(" | ", imported.Diagnostics.Select(x => x.Message)));
        var operation = Assert.IsType<CompilerOnnxStep>(imported.Value!.Operations.Single());
        Assert.Equal(CompilerOperationCapability.Bidirectional, operation.Descriptor.Capability);
        Assert.Equal("Relu", operation.Descriptor.Name);
        Assert.Null(imported.Value.SyntaxBody);

        var generated = Compiler.GenerateSourceCode(imported.Value);
        Assert.True(generated.IsSuccess, string.Join(" | ", generated.Diagnostics.Select(x => x.Message)));
        Assert.Contains("torch.nn.functional.relu(input)", generated.SourceCode());

        var emitted = Compiler.GenerateOnnx(imported.Value);
        Assert.True(emitted.IsSuccess, string.Join(" | ", emitted.Diagnostics.Select(x => x.Message)));
        Assert.Equal("Relu", emitted.Value!.Graph.Nodes.Single().OpType);

        var path = Path.Combine(Path.GetTempPath(), $"onnxify-compiler-relu-source-{Guid.NewGuid():N}.onnx");
        var inputValues = new[] { -3f, -1f, 0.25f, 2f };
        try
        {
            emitted.Value.Save(path, overwrite: true);
            using var session = new global::Microsoft.ML.OnnxRuntime.InferenceSession(path);
            using var results = session.Run(
            [
                global::Microsoft.ML.OnnxRuntime.NamedOnnxValue.CreateFromTensor(
                    "input",
                    new global::Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>(inputValues, [4])),
            ]);
            var runtimeValues = results.Single().AsTensor<float>().ToArray();

            using var torchInput = global::TorchSharp.torch.tensor(
                inputValues,
                [4L],
                dtype: global::TorchSharp.torch.ScalarType.Float32);
            using var torchOutput = global::TorchSharp.torch.nn.functional.relu(torchInput);
            Assert.Equal(torchOutput.data<float>().ToArray(), runtimeValues);
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    [Fact]
    public void UnsupportedReluOverloadReportsAnAnalyzeDiagnostic()
    {
        var imported = Compiler.CreateTreeFromTorchSharp(
            new CSharpTorchSharpSource("return torch.nn.functional.relu(input, input);"));

        Assert.False(imported.IsSuccess);
        var diagnostic = Assert.Single(imported.Diagnostics);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Equal(CompilerDiagnosticStage.Analyze, diagnostic.Stage);
        Assert.Equal(CompilerDiagnosticSeverity.Error, diagnostic.Severity);
        Assert.Contains("one tensor input", diagnostic.Message);
    }

    [Fact]
    public void GeneratedSourceIsCompilableCSharp()
    {
        var treeResult = Compiler.CreateTreeFromTorchSharp(
            new CSharpTorchSharpSource("return input;"));
        Assert.True(treeResult.IsSuccess);

        var generated = Compiler.GenerateSourceCode(treeResult.Value!);
        Assert.True(generated.IsSuccess);

        var compilation = CSharpCompilation.Create(
            "Onnxify.Generated.CompilerTest",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            GetCompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var output = new MemoryStream();
        var emit = compilation.Emit(output);

        Assert.True(
            emit.Success,
            string.Join(Environment.NewLine, emit.Diagnostics.Where(x => x.Severity == DiagnosticSeverity.Error)));
    }

    [Fact]
    public void GeneratedSourceReconstructsAMinimalExecutableModule()
    {
        var treeResult = Compiler.CreateTreeFromTorchSharp(
            new CSharpTorchSharpSource("return input;"));
        Assert.True(treeResult.IsSuccess);
        var generated = Compiler.GenerateSourceCode(treeResult.Value!);
        Assert.True(generated.IsSuccess);

        var compilation = CSharpCompilation.Create(
            "Onnxify.Generated.CompilerExecutionTest",
            [CSharpSyntaxTree.ParseText(generated.SourceCode())],
            GetCompilationReferences(),
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary));
        using var assemblyBytes = new MemoryStream();
        var emit = compilation.Emit(assemblyBytes);
        Assert.True(
            emit.Success,
            string.Join(Environment.NewLine, emit.Diagnostics.Where(x => x.Severity == DiagnosticSeverity.Error)));

        assemblyBytes.Position = 0;
        var assembly = AssemblyLoadContext.Default.LoadFromStream(assemblyBytes);
        var moduleType = assembly.GetType("Onnxify.Generated.GeneratedTorchModule");
        Assert.NotNull(moduleType);
        using var module = (IDisposable)Activator.CreateInstance(moduleType!, "generated")!;
        using var input = global::TorchSharp.torch.tensor(
            new float[] { 1f, 2f },
            new long[] { 2L });
        var output = (global::TorchSharp.torch.Tensor)moduleType!
            .GetMethod("forward")!
            .Invoke(module, [input])!;
        using (output)
        {
            Assert.Equal(input.shape.ToArray(), output.shape.ToArray());
        }
    }

    [Fact]
    public void HelperMethodsLowerToBlocksAndOnnxCalls()
    {
        var result = Compiler.CreateTreeFromTorchSharp(
            CompilerTestSource.WithTensorInputsAndOutputs(
                """
                public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
                {
                    return Project(input);
                }

                private global::TorchSharp.torch.Tensor Project(global::TorchSharp.torch.Tensor value)
                {
                    return value;
                }
                """,
                [CompilerTestSource.Float32("input")],
                [CompilerTestSource.Float32("output")]));

        Assert.True(result.IsSuccess, string.Join(Environment.NewLine, result.Diagnostics.Select(x => x.Message)));
        var tree = Assert.IsType<CompilerComputationTree>(result.Value);
        var helper = Assert.Single(tree.Blocks);
        Assert.Equal("Project", helper.Name);
        var moduleCall = Assert.IsType<CompilerModuleCall>(Assert.Single(tree.Operations));
        Assert.Equal("Project", moduleCall.TargetBlock);
        Assert.Null(tree.SyntaxBody);

        var generated = Compiler.GenerateSourceCode(tree);

        Assert.True(generated.IsSuccess, string.Join(Environment.NewLine, generated.Diagnostics.Select(x => x.Message)));
        Assert.Contains("private global::TorchSharp.torch.Tensor Project", generated.SourceCode());
        Assert.Contains("var output = Project(input);", generated.SourceCode());

        var emitted = Compiler.GenerateOnnx(tree);
        Assert.True(emitted.IsSuccess, string.Join(" | ", emitted.Diagnostics.Select(x => x.Message)));
        Assert.Equal("Identity", Assert.Single(emitted.Value!.Graph.Nodes).OpType);

        var path = Path.Combine(Path.GetTempPath(), $"onnxify-compiler-helper-{Guid.NewGuid():N}.onnx");
        var inputValues = new[] { -1.5f, 0.25f, 2f };
        try
        {
            emitted.Value.Save(path, overwrite: true);
            using var session = new global::Microsoft.ML.OnnxRuntime.InferenceSession(path);
            using var results = session.Run(
            [
                global::Microsoft.ML.OnnxRuntime.NamedOnnxValue.CreateFromTensor(
                    "input",
                    new global::Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>(inputValues, [3])),
            ]);

            Assert.Equal(inputValues, results.Single().AsTensor<float>().ToArray());
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    [Fact]
    public void NestedHelperCallsInlineToOnnxAndPreserveMappingSemantics()
    {
        // The helper tree is intentionally composed only from the already verified ReLU mapping (OXY-024).
        var result = Compiler.CreateTreeFromTorchSharp(
            CompilerTestSource.WithTensorInputsAndOutputs(
                """
                public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
                {
                    return Outer(input);
                }

                private global::TorchSharp.torch.Tensor Outer(global::TorchSharp.torch.Tensor value)
                {
                    return Inner(value);
                }

                private global::TorchSharp.torch.Tensor Inner(global::TorchSharp.torch.Tensor value)
                {
                    return torch.nn.functional.relu(value);
                }
                """,
                [CompilerTestSource.Float32("input")],
                [CompilerTestSource.Float32("output")]));

        Assert.True(result.IsSuccess, string.Join(" | ", result.Diagnostics.Select(x => x.Message)));
        var tree = Assert.IsType<CompilerComputationTree>(result.Value);
        Assert.Equal(["Outer", "Inner"], tree.Blocks.Select(block => block.Name));
        Assert.Null(tree.SyntaxBody);
        Assert.Equal("Outer", Assert.IsType<CompilerModuleCall>(Assert.Single(tree.Operations)).TargetBlock);

        var emitted = Compiler.GenerateOnnx(tree);
        Assert.True(emitted.IsSuccess, string.Join(" | ", emitted.Diagnostics.Select(x => x.Message)));
        Assert.Equal("Relu", Assert.Single(emitted.Value!.Graph.Nodes).OpType);
        AssertOnnxOutput(emitted.Value, [-1f, 0.5f, 2f], [0f, 0.5f, 2f]);
    }

    [Fact]
    public void HelperScalarArgumentBindsToActivationAttribute()
    {
        var result = Compiler.CreateTreeFromTorchSharp(
            CompilerTestSource.WithTensorInputsAndOutputs(
                """
                public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
                {
                    return ApplySlope(input, 0.25f);
                }

                private global::TorchSharp.torch.Tensor ApplySlope(global::TorchSharp.torch.Tensor value, float slope)
                {
                    return torch.nn.functional.leaky_relu(value, slope);
                }
                """,
                [CompilerTestSource.Float32("input")],
                [CompilerTestSource.Float32("output")]));

        Assert.True(result.IsSuccess, string.Join(" | ", result.Diagnostics.Select(x => x.Message)));
        var tree = Assert.IsType<CompilerComputationTree>(result.Value);
        var moduleCall = Assert.IsType<CompilerModuleCall>(Assert.Single(tree.Operations));
        Assert.Equal(2, moduleCall.Arguments.Count);
        Assert.IsType<CompilerLiteralExpression>(moduleCall.Arguments[1]);

        var generated = Compiler.GenerateSourceCode(tree);
        Assert.True(generated.IsSuccess, string.Join(" | ", generated.Diagnostics.Select(x => x.Message)));
        Assert.Contains("ApplySlope(input, 0.25f)", generated.SourceCode());
        Assert.Contains("float slope", generated.SourceCode());

        var emitted = Compiler.GenerateOnnx(tree);
        Assert.True(emitted.IsSuccess, string.Join(" | ", emitted.Diagnostics.Select(x => x.Message)));
        var node = Assert.Single(emitted.Value!.Graph.Nodes);
        Assert.Equal("LeakyRelu", node.OpType);
        Assert.Equal(0.25f, Assert.IsType<OnnxAttribute<float>>(node.Attributes.Single()).Value);
        AssertOnnxOutput(emitted.Value, [-2f, 0.5f, 2f], [-0.5f, 0.5f, 2f]);
    }

    [Fact]
    public void TupleDeconstructionLowersHelperReturnsInOrder()
    {
        var result = Compiler.CreateTreeFromTorchSharp(
            CompilerTestSource.WithTensorInputsAndOutputs(
                """
                public (global::TorchSharp.torch.Tensor, global::TorchSharp.torch.Tensor) forward(global::TorchSharp.torch.Tensor input)
                {
                    var (first, second) = Split(input);
                    return (first, second);
                }

                private (global::TorchSharp.torch.Tensor, global::TorchSharp.torch.Tensor) Split(global::TorchSharp.torch.Tensor value)
                {
                    return (value, value);
                }
                """,
                [CompilerTestSource.Float32("input")],
                [CompilerTestSource.Float32("output0"), CompilerTestSource.Float32("output1")]));

        Assert.True(result.IsSuccess, string.Join(" | ", result.Diagnostics.Select(x => x.Message)));
        var tree = Assert.IsType<CompilerComputationTree>(result.Value);
        Assert.Null(tree.SyntaxBody);
        var call = Assert.IsType<CompilerModuleCall>(Assert.Single(tree.Operations));
        Assert.Equal("Split", call.TargetBlock);
        Assert.Equal(["output0", "output1"], call.Outputs.Select(output => output.Name));

        var generated = Compiler.GenerateSourceCode(tree);
        Assert.True(generated.IsSuccess, string.Join(" | ", generated.Diagnostics.Select(x => x.Message)));
        Assert.Contains("var (output0, output1) = Split(input);", generated.SourceCode());

        var emitted = Compiler.GenerateOnnx(tree);
        Assert.True(emitted.IsSuccess, string.Join(" | ", emitted.Diagnostics.Select(x => x.Message)));
        Assert.Equal(["Identity", "Identity"], emitted.Value!.Graph.Nodes.Select(node => node.OpType));

        var path = Path.Combine(Path.GetTempPath(), $"onnxify-compiler-tuple-{Guid.NewGuid():N}.onnx");
        var inputValues = new[] { -1f, 0.5f, 2f };
        try
        {
            emitted.Value.Save(path, overwrite: true);
            using var session = new global::Microsoft.ML.OnnxRuntime.InferenceSession(path);
            using var results = session.Run(
            [
                global::Microsoft.ML.OnnxRuntime.NamedOnnxValue.CreateFromTensor(
                    "input",
                    new global::Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>(inputValues, [inputValues.Length])),
            ]);

            Assert.Equal(["output0", "output1"], results.Select(output => output.Name).OrderBy(name => name));
            foreach (var output in results)
            {
                Assert.Equal(inputValues, output.AsTensor<float>().ToArray());
            }
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    [Fact]
    public void StaticallySelectedIfBranchLowersThroughSharedMapping()
    {
        var result = Compiler.CreateTreeFromTorchSharp(
            CompilerTestSource.WithTensorInputs(
                """
                public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
                {
                    if (true)
                    {
                        return torch.nn.functional.relu(input);
                    }
                    else
                    {
                        return torch.nn.functional.tanh(input);
                    }
                }
                """,
                CompilerTestSource.Float32("input")));

        Assert.True(result.IsSuccess, string.Join(" | ", result.Diagnostics.Select(x => x.Message)));
        var tree = Assert.IsType<CompilerComputationTree>(result.Value);
        Assert.Null(tree.SyntaxBody);
        Assert.Equal("Relu", Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Operations)).Descriptor.Name);

        var emitted = Compiler.GenerateOnnx(tree);
        Assert.True(emitted.IsSuccess, string.Join(" | ", emitted.Diagnostics.Select(x => x.Message)));
        Assert.Equal("Relu", Assert.Single(emitted.Value!.Graph.Nodes).OpType);
        AssertOnnxOutput(emitted.Value, [-1f, 0.5f, 2f], [0f, 0.5f, 2f]);
    }

    [Fact]
    public void NoGradScopeIsTransparentWhenLoweringToOnnx()
    {
        var result = Compiler.CreateTreeFromTorchSharp(
            CompilerTestSource.WithTensorInputs(
                """
                public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
                {
                    using (torch.no_grad())
                    {
                        return torch.nn.functional.relu(input);
                    }
                }
                """,
                CompilerTestSource.Float32("input")));

        Assert.True(result.IsSuccess, string.Join(" | ", result.Diagnostics.Select(x => x.Message)));
        var tree = Assert.IsType<CompilerComputationTree>(result.Value);
        Assert.Null(tree.SyntaxBody);
        Assert.Equal("Relu", Assert.IsType<CompilerOnnxStep>(Assert.Single(tree.Operations)).Descriptor.Name);

        var emitted = Compiler.GenerateOnnx(tree);
        Assert.True(emitted.IsSuccess, string.Join(" | ", emitted.Diagnostics.Select(x => x.Message)));
        Assert.Equal("Relu", Assert.Single(emitted.Value!.Graph.Nodes).OpType);
        AssertOnnxOutput(emitted.Value, [-1f, 0.5f, 2f], [0f, 0.5f, 2f]);
    }

    [Fact]
    public void LiteralArrayForeachIsPreservedForTorchSharpGeneration()
    {
        var result = Compiler.CreateTreeFromTorchSharp(
            new CSharpTorchSharpSource(
                """
                public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
                {
                    var values = new[] { 1f, 2f };
                    var output = input;
                    foreach (var value in values)
                    {
                        output = output + value;
                    }
                    return output;
                }
                """));

        Assert.True(result.IsSuccess, string.Join(" | ", result.Diagnostics.Select(x => x.Message)));
        var tree = Assert.IsType<CompilerComputationTree>(result.Value);
        Assert.Contains(tree.SyntaxBody!.Statements, statement => statement is CompilerStaticForeachStatement);

        var generated = Compiler.GenerateSourceCode(tree);
        Assert.True(generated.IsSuccess, string.Join(" | ", generated.Diagnostics.Select(x => x.Message)));
        Assert.Contains("foreach (var value in values)", generated.SourceCode());
    }

    private static void AssertOnnxOutput(
        OnnxModel model,
        float[] inputValues,
        float[] expectedValues
    )
    {
        var path = Path.Combine(Path.GetTempPath(), $"onnxify-compiler-static-{Guid.NewGuid():N}.onnx");
        try
        {
            model.Save(path, overwrite: true);
            using var session = new global::Microsoft.ML.OnnxRuntime.InferenceSession(path);
            using var results = session.Run(
            [
                global::Microsoft.ML.OnnxRuntime.NamedOnnxValue.CreateFromTensor(
                    "input",
                    new global::Microsoft.ML.OnnxRuntime.Tensors.DenseTensor<float>(inputValues, [inputValues.Length])),
            ]);
            var actualValues = results.Single().AsTensor<float>().ToArray();
            Assert.Equal(expectedValues, actualValues);
        }
        finally
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
    }

    [Fact]
    public void ModuleCallsAreEmittedThroughReusableBlocks()
    {
        var builder = new CompilerComputationTreeBuilder("module-call");
        builder.AddInput(new CompilerValue("input", new CompilerTensorType(CompilerElementType.Float32, null)));
        builder.AddOutput(new CompilerValue("output", new CompilerTensorType(CompilerElementType.Float32, null)));
        builder.AddBlock(
            new CompilerComputationBlock(
                "Project",
                [new CompilerValueReference("value")],
                [new CompilerValueReference("result")],
                new CompilerBlockStatement(
                [
                    new CompilerReturnStatement(new CompilerReferenceExpression("value")),
                ])));
        builder.AddOperation(
            new CompilerModuleCall(
                "project-call",
                "Project",
                [new CompilerValueReference("input")],
                [new CompilerValueReference("output")]));

        var generated = Compiler.GenerateSourceCode(builder.Build());

        Assert.True(generated.IsSuccess, string.Join(Environment.NewLine, generated.Diagnostics.Select(x => x.Message)));
        Assert.Contains("var output = Project(input);", generated.SourceCode());
        Assert.Contains("return output;", generated.SourceCode());
    }

    [Fact]
    public void RuntimeIfIsRetainedWithItsSourceSpan()
    {
        var result = Compiler.CreateTreeFromTorchSharp(
            new CSharpTorchSharpSource(
                """
                public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
                {
                    if (input is not null)
                    {
                        return input;
                    }
                    return input;
                }
                """));

        Assert.True(result.IsSuccess, string.Join(Environment.NewLine, result.Diagnostics.Select(x => x.Message)));
        var conditional = Assert.IsType<CompilerRuntimeIfStatement>(result.Value!.SyntaxBody!.Statements[0]);
        Assert.Equal(CompilerSourceSpanKind.CSharp, conditional.Span!.Kind);
    }

    [Fact]
    public void DynamicForeachCollectionIsReportedAsAnAnalyzeError()
    {
        var result = Compiler.CreateTreeFromTorchSharp(
            new CSharpTorchSharpSource(
                """
                public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
                {
                    foreach (var item in GetValues(input))
                    {
                        input = input;
                    }
                    return input;
                }
                """));

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Equal(CompilerDiagnosticStage.Analyze, diagnostic.Stage);
        Assert.Contains("compile-time array", diagnostic.Message);
        Assert.NotNull(diagnostic.Span);
    }

    [Fact]
    public void RecursiveCallsAreReportedWithCallerAndSourceSpan()
    {
        var result = Compiler.CreateTreeFromTorchSharp(
            new CSharpTorchSharpSource(
                """
                public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
                {
                    return forward(input);
                }
                """));

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Equal(CompilerDiagnosticStage.Analyze, diagnostic.Stage);
        Assert.Equal("forward", diagnostic.Context!.Caller);
        Assert.NotNull(diagnostic.Span);
    }

    [Fact]
    public void DynamicModuleForwardDispatchIsReportedExplicitly()
    {
        var result = Compiler.CreateTreeFromTorchSharp(
            new CSharpTorchSharpSource(
                """
                public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
                {
                    return child.forward(input);
                }
                """));

        Assert.False(result.IsSuccess);
        var diagnostic = Assert.Single(result.Diagnostics);
        Assert.Equal(CompilerDiagnosticCodes.Unsupported, diagnostic.Code);
        Assert.Equal(CompilerDiagnosticStage.Analyze, diagnostic.Stage);
        Assert.Contains("Dynamic module forward dispatch", diagnostic.Message);
        Assert.NotNull(diagnostic.Span);
        Assert.Equal("forward", diagnostic.Context!.Caller);
    }

    [Fact]
    public void CompilerDescriptorIsImmutableAndStructurallyComparable()
    {
        var descriptor = new CompilerTorchSharpModuleDescriptor(
            typeof(CSharpCompilerTests).Assembly.Location,
            typeof(CSharpCompilerTests).FullName!,
            inputs:
            [
                new CompilerTorchSharpValueDescriptor(
                    "input",
                    new CompilerTensorType(
                        CompilerElementType.Float32,
                        [new CompilerSymbolicDimension("batch")])),
            ],
            outputs:
            [
                new CompilerTorchSharpValueDescriptor(
                    "output",
                    new CompilerTensorType(
                        CompilerElementType.Float32,
                        [new CompilerSymbolicDimension("batch")])),
            ],
            stateMembers:
            [
                new CompilerTorchSharpStateMemberDescriptor(
                    "threshold",
                    CompilerStateMemberKind.Initializer,
                    new CompilerScalarType(CompilerElementType.Float32),
                    new CompilerFloatingPointLiteral(CompilerElementType.Float32, 1.5)),
            ]);

        var equivalent = new CompilerTorchSharpModuleDescriptor(
            typeof(CSharpCompilerTests).Assembly.Location,
            typeof(CSharpCompilerTests).FullName!,
            inputs:
            [
                new CompilerTorchSharpValueDescriptor(
                    "input",
                    new CompilerTensorType(
                        CompilerElementType.Float32,
                        [new CompilerSymbolicDimension("batch")])),
            ],
            outputs:
            [
                new CompilerTorchSharpValueDescriptor(
                    "output",
                    new CompilerTensorType(
                        CompilerElementType.Float32,
                        [new CompilerSymbolicDimension("batch")])),
            ],
            stateMembers:
            [
                new CompilerTorchSharpStateMemberDescriptor(
                    "threshold",
                    CompilerStateMemberKind.Initializer,
                    new CompilerScalarType(CompilerElementType.Float32),
                    new CompilerFloatingPointLiteral(CompilerElementType.Float32, 1.5)),
            ]);

        Assert.Equal(descriptor, equivalent);
        Assert.Equal(descriptor.GetHashCode(), equivalent.GetHashCode());
    }

    [Fact]
    public void CompiledModuleDescriptorCanBeDecompiledWithoutTorchSharpInCompilerApi()
    {
        var descriptor = new CompilerTorchSharpModuleDescriptor(
            typeof(DescriptorFixture).Assembly.Location,
            typeof(DescriptorFixture).FullName!,
            methodName: nameof(DescriptorFixture.forward),
            methodMetadataToken: typeof(DescriptorFixture).GetMethod(nameof(DescriptorFixture.forward))!.MetadataToken,
            inputs:
            [
                new CompilerTorchSharpValueDescriptor(
                    "input",
                    new CompilerTensorType(CompilerElementType.Float32, null)),
            ],
            outputs:
            [
                new CompilerTorchSharpValueDescriptor(
                    "output",
                    new CompilerTensorType(CompilerElementType.Float32, null)),
            ]);

        var result = Compiler.CreateTreeFromTorchSharp(new CSharpTorchSharpSource(descriptor));

        Assert.True(result.IsSuccess, string.Join(Environment.NewLine, result.Diagnostics.Select(x => x.Message)));
        Assert.NotNull(result.Value!.SyntaxBody);
        Assert.Contains(result.Value.SyntaxBody!.Statements, x => x is CompilerReturnStatement);
    }

    [Fact]
    public void TorchSharpAdapterExposesACompilerNeutralDescriptor()
    {
        using var module = new AdapterFixture();

        var source = TorchSharpCompilerAdapter.CreateSource(module);

        Assert.Equal(CompilerSourceKind.CSharpTorchSharp, source.Kind);
        Assert.NotNull(source.Module);
        Assert.Equal(typeof(AdapterFixture).Assembly.Location, source.Module!.AssemblyPath);
        Assert.Equal(nameof(AdapterFixture.forward), source.Module.MethodName);
        Assert.Equal(CompilerElementType.Float32, Assert.IsType<CompilerTensorType>(Assert.Single(source.Module.Inputs).Type).ElementType);
        var inputDimensions = Assert.IsType<CompilerTensorType>(Assert.Single(source.Module.Inputs).Type).Dimensions!;
        Assert.Equal("batch", Assert.IsType<CompilerSymbolicDimension>(inputDimensions[0]).Name);
        Assert.Equal(3, Assert.IsType<CompilerFixedDimension>(inputDimensions[1]).Value);
        Assert.Equal(CompilerElementType.Float32, Assert.IsType<CompilerTensorType>(Assert.Single(source.Module.Outputs).Type).ElementType);

        var result = Compiler.CreateTreeFromTorchSharp(source);

        Assert.True(result.IsSuccess, string.Join(Environment.NewLine, result.Diagnostics.Select(x => x.Message)));
        Assert.Single(result.Value!.Inputs);
    }

    [Fact]
    public void TorchSharpAdapterAndCompilerFlattenNestedUserModules()
    {
        using var module = new ParentAdapterFixture();

        var source = TorchSharpCompilerAdapter.CreateSource(module);
        var child = Assert.Single(source.Module!.ChildModules);
        Assert.NotNull(child.Module);
        Assert.Single(child.Module!.ChildModules);
        Assert.NotNull(child.Module.ChildModules[0].Module);

        var imported = Compiler.CreateTreeFromTorchSharp(source);
        Assert.True(imported.IsSuccess, string.Join(" | ", imported.Diagnostics.Select(x => x.Message)));
        var tree = Assert.IsType<CompilerComputationTree>(imported.Value);
        Assert.Contains(tree.Blocks, block => block.Name == "_child__forward");
        Assert.Contains(tree.Blocks, block => block.Name == "_child___inner__forward");
        var childCall = Assert.IsType<CompilerModuleCall>(Assert.Single(tree.Operations));
        Assert.Equal("_child__forward", childCall.TargetBlock);

        var generated = Compiler.GenerateSourceCode(tree);
        Assert.True(generated.IsSuccess, string.Join(" | ", generated.Diagnostics.Select(x => x.Message)));
        Assert.Contains("_child__forward(input)", generated.SourceCode());
        Assert.Contains("_child___inner__forward(input)", generated.SourceCode());

        var emitted = Compiler.GenerateOnnx(tree);
        Assert.True(emitted.IsSuccess, string.Join(" | ", emitted.Diagnostics.Select(x => x.Message)));
        Assert.Equal("Relu", Assert.Single(emitted.Value!.Graph.Nodes).OpType);
        AssertOnnxOutput(emitted.Value, [-1f, 0.5f, 2f], [0f, 0.5f, 2f]);
    }

    private sealed class DescriptorFixture
    {
        public global::TorchSharp.torch.Tensor forward(global::TorchSharp.torch.Tensor input)
        {
            return input;
        }
    }

    [ModuleInput("input", global::TorchSharp.torch.ScalarType.Float32, "batch", 3)]
    [ModuleOutput("output", global::TorchSharp.torch.ScalarType.Float32, "batch", 3)]
    private sealed class AdapterFixture
        : global::TorchSharp.torch.nn.Module<
            global::TorchSharp.torch.Tensor,
            global::TorchSharp.torch.Tensor>
    {
        public AdapterFixture()
            : base(nameof(AdapterFixture))
        {
        }

        public override global::TorchSharp.torch.Tensor forward(
            global::TorchSharp.torch.Tensor input)
        {
            return input;
        }
    }

    private sealed class ParentAdapterFixture
        : global::TorchSharp.torch.nn.Module<
            global::TorchSharp.torch.Tensor,
            global::TorchSharp.torch.Tensor>
    {
        private readonly ChildAdapterFixture _child;

        public ParentAdapterFixture()
            : base(nameof(ParentAdapterFixture))
        {
            _child = new ChildAdapterFixture();
            RegisterComponents();
        }

        public override global::TorchSharp.torch.Tensor forward(
            global::TorchSharp.torch.Tensor input
        )
        {
            return _child.forward(input);
        }
    }

    private sealed class ChildAdapterFixture
        : global::TorchSharp.torch.nn.Module<
            global::TorchSharp.torch.Tensor,
            global::TorchSharp.torch.Tensor>
    {
        private readonly GrandchildAdapterFixture _inner;

        public ChildAdapterFixture()
            : base(nameof(ChildAdapterFixture))
        {
            _inner = new GrandchildAdapterFixture();
            RegisterComponents();
        }

        public override global::TorchSharp.torch.Tensor forward(
            global::TorchSharp.torch.Tensor input
        )
        {
            return _inner.forward(input);
        }
    }

    private sealed class GrandchildAdapterFixture
        : global::TorchSharp.torch.nn.Module<
            global::TorchSharp.torch.Tensor,
            global::TorchSharp.torch.Tensor>
    {
        public GrandchildAdapterFixture()
            : base(nameof(GrandchildAdapterFixture))
        {
        }

        public override global::TorchSharp.torch.Tensor forward(
            global::TorchSharp.torch.Tensor input
        )
        {
            return global::TorchSharp.torch.nn.functional.relu(input);
        }
    }

    private static IEnumerable<MetadataReference> GetCompilationReferences()
    {
        var trustedPlatformAssemblies = (string?)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES");
        if (!string.IsNullOrWhiteSpace(trustedPlatformAssemblies))
        {
            foreach (var path in trustedPlatformAssemblies.Split(Path.PathSeparator))
            {
                yield return MetadataReference.CreateFromFile(path);
            }
        }

        yield return MetadataReference.CreateFromFile(typeof(global::TorchSharp.torch.Tensor).Assembly.Location);
    }
}
