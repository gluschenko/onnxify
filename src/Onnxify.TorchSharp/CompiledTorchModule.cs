using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Runtime.Loader;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Onnxify.Compiler;

namespace Onnxify.TorchSharp;

/// <summary>Compiles generated TorchSharp C# modules at runtime and creates executable instances.</summary>
public static class TorchSharpModuleCompiler
{
    /// <summary>Generates, compiles, and loads a TorchSharp module from a compiler computation tree.</summary>
    public static CompilerResult<CompiledTorchModule> Compile(
        CompilerComputationTree tree,
        Stream? weights = null,
        CompilerCSharpGenerationOptions? generationOptions = null
    )
    {
        ArgumentNullException.ThrowIfNull(tree);
        var generated = global::Onnxify.Compiler.Compiler.GenerateSourceCode(tree, generationOptions);
        if (!generated.IsSuccess || generated.Value is null)
        {
            return CompilerResult<CompiledTorchModule>.Failure(generated.Diagnostics);
        }

        var options = generationOptions ?? new CompilerCSharpGenerationOptions();
        if (weights is null && options.WeightStorage == CompilerWeightStorageKind.Safetensors)
        {
            var generatedWeights = generated.Value.OfType<BinaryFile>().SingleOrDefault();
            if (generatedWeights is not null)
            {
                using var generatedStream = new MemoryStream(
                    generatedWeights.Data.ToArray(),
                    writable: false
                );
                return CompileCore(
                    artifacts: generated.Value,
                    inputNames: tree.Inputs.Select(static value => value.Name).ToArray(),
                    outputNames: tree.Outputs.Select(static value => value.Name).ToArray(),
                    weights: generatedStream,
                    weightsModel: null,
                    moduleTypeName: $"{options.Namespace}.{options.ClassName}",
                    priorDiagnostics: generated.Diagnostics
                );
            }
        }

        var hasOnnxWeights = tree.Parameters.Concat(tree.Buffers).Concat(tree.Initializers)
            .Any(static member => member.IsOnnxInitializer && member.Value is CompilerTensorLiteral);
        if (weights is null && options.WeightStorage == CompilerWeightStorageKind.Onnx && hasOnnxWeights)
        {
            var generatedModel = global::Onnxify.Compiler.Compiler.GenerateOnnx(tree);
            if (!generatedModel.IsSuccess || generatedModel.Value is null)
            {
                return CompilerResult<CompiledTorchModule>.Failure(generated.Diagnostics.Concat(generatedModel.Diagnostics));
            }

            return CompileCore(
                artifacts: generated.Value,
                inputNames: tree.Inputs.Select(static value => value.Name).ToArray(),
                outputNames: tree.Outputs.Select(static value => value.Name).ToArray(),
                weights: null,
                weightsModel: generatedModel.Value,
                moduleTypeName: $"{options.Namespace}.{options.ClassName}",
                priorDiagnostics: generated.Diagnostics.Concat(generatedModel.Diagnostics)
            );
        }

        return CompileCore(
            artifacts: generated.Value,
            inputNames: tree.Inputs.Select(static value => value.Name).ToArray(),
            outputNames: tree.Outputs.Select(static value => value.Name).ToArray(),
            weights: weights,
            weightsModel: null,
            moduleTypeName: $"{options.Namespace}.{options.ClassName}",
            priorDiagnostics: generated.Diagnostics
        );
    }

    /// <summary>Generates, compiles, and loads a TorchSharp module from an ONNX model in memory.</summary>
    public static CompilerResult<CompiledTorchModule> Compile(
        OnnxModel model,
        CompilerCSharpGenerationOptions? generationOptions = null
    )
    {
        ArgumentNullException.ThrowIfNull(model);
        var options = new CompilerCSharpGenerationOptions
        {
            Namespace = generationOptions?.Namespace ?? "Onnxify.Generated",
            ClassName = generationOptions?.ClassName ?? "GeneratedTorchModule",
            ModuleName = generationOptions?.ModuleName ?? "GeneratedTorchModule",
            IncludeNullableContext = generationOptions?.IncludeNullableContext ?? true,
            WeightStorage = CompilerWeightStorageKind.Onnx,
            SourceFileName = generationOptions?.SourceFileName ?? "GeneratedTorchModule.cs",
        };
        var tree = global::Onnxify.Compiler.Compiler.CreateTreeFromOnnx(model);
        if (!tree.IsSuccess || tree.Value is null)
        {
            return CompilerResult<CompiledTorchModule>.Failure(tree.Diagnostics);
        }

        var generated = global::Onnxify.Compiler.Compiler.GenerateSourceCode(
            tree: tree.Value,
            options: options
        );
        if (!generated.IsSuccess || generated.Value is null)
        {
            return CompilerResult<CompiledTorchModule>.Failure(tree.Diagnostics.Concat(generated.Diagnostics));
        }

        return CompileCore(
            artifacts: generated.Value,
            inputNames: tree.Value.Inputs.Select(static value => value.Name).ToArray(),
            outputNames: tree.Value.Outputs.Select(static value => value.Name).ToArray(),
            weights: null,
            weightsModel: model,
            moduleTypeName: $"{options.Namespace}.{options.ClassName}",
            priorDiagnostics: tree.Diagnostics.Concat(generated.Diagnostics)
        );
    }

    /// <summary>Compiles generated source artifacts and loads their module, optionally supplying weights as a stream.</summary>
    public static CompilerResult<CompiledTorchModule> Compile(
        IEnumerable<IFile> generatedArtifacts,
        Stream? weights = null,
        string? moduleTypeName = null
    )
    {
        ArgumentNullException.ThrowIfNull(generatedArtifacts);
        var artifacts = generatedArtifacts.ToArray();
        if (weights is null && artifacts.OfType<BinaryFile>().SingleOrDefault() is { } binaryWeights)
        {
            using var generatedStream = new MemoryStream(
                binaryWeights.Data.ToArray(),
                writable: false
            );
            return CompileCore(
                artifacts: artifacts,
                inputNames: null,
                outputNames: null,
                weights: generatedStream,
                weightsModel: null,
                moduleTypeName: moduleTypeName,
                priorDiagnostics: null
            );
        }
        return CompileCore(
            artifacts: artifacts,
            inputNames: null,
            outputNames: null,
            weights: weights,
            weightsModel: null,
            moduleTypeName: moduleTypeName,
            priorDiagnostics: null
        );
    }

    /// <summary>Compiles generated source artifacts with an explicit tensor contract and optional stream weights.</summary>
    public static CompilerResult<CompiledTorchModule> Compile(
        IEnumerable<IFile> generatedArtifacts,
        Stream? weights,
        TorchSharpModuleCompilationOptions compilationOptions
    )
    {
        ArgumentNullException.ThrowIfNull(generatedArtifacts);
        ArgumentNullException.ThrowIfNull(compilationOptions);
        var artifacts = generatedArtifacts.ToArray();
        if (weights is null && artifacts.OfType<BinaryFile>().SingleOrDefault() is { } binaryWeights)
        {
            using var generatedStream = new MemoryStream(binaryWeights.Data.ToArray(), writable: false);
            return CompileCore(
                artifacts: artifacts,
                inputNames: compilationOptions.InputNames?.ToArray(),
                outputNames: compilationOptions.OutputNames?.ToArray(),
                weights: generatedStream,
                weightsModel: null,
                moduleTypeName: compilationOptions.ModuleTypeName,
                priorDiagnostics: null
            );
        }
        return CompileCore(
            artifacts: artifacts,
            inputNames: compilationOptions.InputNames?.ToArray(),
            outputNames: compilationOptions.OutputNames?.ToArray(),
            weights: weights,
            weightsModel: null,
            moduleTypeName: compilationOptions.ModuleTypeName,
            priorDiagnostics: null
        );
    }

    /// <summary>Compiles generated source artifacts and loads their module using an in-memory ONNX model for weights.</summary>
    public static CompilerResult<CompiledTorchModule> Compile(
        IEnumerable<IFile> generatedArtifacts,
        OnnxModel weightsModel,
        string? moduleTypeName = null
    )
    {
        ArgumentNullException.ThrowIfNull(generatedArtifacts);
        ArgumentNullException.ThrowIfNull(weightsModel);
        return CompileCore(
            artifacts: generatedArtifacts,
            inputNames: null,
            outputNames: null,
            weights: null,
            weightsModel: weightsModel,
            moduleTypeName: moduleTypeName,
            priorDiagnostics: null
        );
    }

    /// <summary>Compiles source artifacts with an explicit tensor contract and in-memory ONNX weights.</summary>
    public static CompilerResult<CompiledTorchModule> Compile(
        IEnumerable<IFile> generatedArtifacts,
        OnnxModel weightsModel,
        TorchSharpModuleCompilationOptions compilationOptions
    )
    {
        ArgumentNullException.ThrowIfNull(generatedArtifacts);
        ArgumentNullException.ThrowIfNull(weightsModel);
        ArgumentNullException.ThrowIfNull(compilationOptions);
        return CompileCore(
            artifacts: generatedArtifacts,
            inputNames: compilationOptions.InputNames?.ToArray(),
            outputNames: compilationOptions.OutputNames?.ToArray(),
            weights: null,
            weightsModel: weightsModel,
            moduleTypeName: compilationOptions.ModuleTypeName,
            priorDiagnostics: null
        );
    }

    private static CompilerResult<CompiledTorchModule> CompileCore(
        IEnumerable<IFile> artifacts,
        string[]? inputNames,
        string[]? outputNames,
        Stream? weights,
        OnnxModel? weightsModel,
        string? moduleTypeName,
        IEnumerable<CompilerDiagnostic>? priorDiagnostics
    )
    {
        var diagnostics = new List<CompilerDiagnostic>(priorDiagnostics ?? []);
        var sources = artifacts.OfType<SourceCodeFile>().ToArray();
        if (sources.Length == 0)
        {
            diagnostics.Add(Error("No generated C# source artifacts were provided."));
            return CompilerResult<CompiledTorchModule>.Failure(diagnostics);
        }

        var assemblyName = $"Onnxify.DynamicTorchModule.{Guid.NewGuid():N}";
        var syntaxTrees = sources.Select(source => CSharpSyntaxTree.ParseText(
            source.Content,
            new CSharpParseOptions(LanguageVersion.Latest),
            source.Name)).ToArray();
        var compilation = CSharpCompilation.Create(
            assemblyName: assemblyName,
            syntaxTrees: syntaxTrees,
            references: GetMetadataReferences(),
            options: new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary)
        );

        using var assemblyStream = new MemoryStream();
        var emit = compilation.Emit(assemblyStream);
        diagnostics.AddRange(emit.Diagnostics
            .Where(static diagnostic => diagnostic.Severity is DiagnosticSeverity.Error or DiagnosticSeverity.Warning)
            .Select(ToCompilerDiagnostic));
        if (!emit.Success)
        {
            return CompilerResult<CompiledTorchModule>.Failure(diagnostics);
        }

        assemblyStream.Position = 0;
        var assemblyPath = Path.Combine(
            Path.GetTempPath(),
            $"{assemblyName}.dll"
        );
        File.WriteAllBytes(assemblyPath, assemblyStream.ToArray());
        var loadContext = new AssemblyLoadContext(assemblyName, isCollectible: true);
        loadContext.Resolving += ResolveFromDefaultContext;
        try
        {
            var assembly = loadContext.LoadFromAssemblyPath(assemblyPath);
            var candidates = assembly.GetTypes()
                .Where(type =>
                    type.IsPublic
                    && !type.ContainsGenericParameters
                    && typeof(global::TorchSharp.torch.nn.Module).IsAssignableFrom(type))
                .ToArray();
            var moduleType = moduleTypeName is null
                ? candidates.SingleOrDefault()
                : assembly.GetType(moduleTypeName, throwOnError: false, ignoreCase: false);
            if (moduleType is null || !typeof(global::TorchSharp.torch.nn.Module).IsAssignableFrom(moduleType))
            {
                var message = moduleTypeName is null
                    ? $"Expected one public TorchSharp module type, found {candidates.Length}. Specify its fully qualified type name."
                    : $"Type '{moduleTypeName}' is not a public TorchSharp module in the generated assembly.";
                throw new InvalidOperationException(message);
            }

            var inputNamesFromContract = inputNames ?? GetContractNames<ModuleInputAttribute>(moduleType);
            var outputNamesFromContract = outputNames ?? GetContractNames<ModuleOutputAttribute>(moduleType);
            var module = CreateModule(moduleType, weights, weightsModel);
            return CompilerResult<CompiledTorchModule>.Success(
                value: new CompiledTorchModule(
                    module: module,
                    loadContext: loadContext,
                    assemblyPath: assemblyPath,
                    inputNames: inputNamesFromContract,
                    outputNames: outputNamesFromContract
                ),
                diagnostics: diagnostics
            );
        }
        catch (Exception exception)
        {
            var unloadReference = DisposeModuleAndUnload(null, loadContext);
            TryDeleteAssemblyFile(assemblyPath, unloadReference);
            diagnostics.Add(Error(exception.InnerException?.Message ?? exception.Message));
            return CompilerResult<CompiledTorchModule>.Failure(diagnostics);
        }
    }

    internal static void TryDeleteAssemblyFile(string path, WeakReference? loadContext = null)
    {
        for (var attempt = 0; attempt < 4; attempt++)
        {
            try
            {
                if (loadContext?.IsAlive == true)
                {
                    GC.Collect();
                    GC.WaitForPendingFinalizers();
                    GC.Collect();
                    continue;
                }

                File.Delete(path);
                return;
            }
            catch (IOException)
            {
                if (attempt == 3)
                {
                    return;
                }
                GC.Collect();
                GC.WaitForPendingFinalizers();
                GC.Collect();
            }
            catch (UnauthorizedAccessException)
            {
                return;
            }
        }
    }

    private static global::TorchSharp.torch.nn.Module CreateModule(
        Type moduleType,
        Stream? weights,
        OnnxModel? weightsModel
    )
    {
        var streamConstructor = moduleType.GetConstructor([typeof(Stream), typeof(string)])
            ?? moduleType.GetConstructor([typeof(Stream)]);
        var modelConstructor = moduleType.GetConstructor([typeof(OnnxModel), typeof(string)])
            ?? moduleType.GetConstructor([typeof(OnnxModel)]);
        object? instance;
        if (weightsModel is not null && modelConstructor is not null)
        {
            instance = modelConstructor.Invoke(modelConstructor.GetParameters().Length == 1
                ? [weightsModel]
                : [weightsModel, moduleType.Name]);
        }
        else if (weights is not null && streamConstructor is not null)
        {
            instance = streamConstructor.Invoke(streamConstructor.GetParameters().Length == 1
                ? [weights]
                : [weights, moduleType.Name]);
        }
        else
        {
            if (weightsModel is not null)
            {
                var parameterless = moduleType.GetConstructor(Type.EmptyTypes);
                var nameConstructor = moduleType.GetConstructor([typeof(string)]);
                instance = parameterless is not null
                    ? parameterless.Invoke(null)
                    : nameConstructor?.Invoke([moduleType.Name]);
                if (instance is null)
                {
                    throw new InvalidOperationException("The generated module has no supported constructor.");
                }
                var loadMethod = moduleType.GetMethod("LoadWeightsFromOnnx", [typeof(OnnxModel)]);
                if (loadMethod is not null)
                {
                    InvokeUnwrapped(loadMethod, instance, [weightsModel]);
                }
            }
            else
            {
                if (streamConstructor is not null)
                {
                    throw new InvalidOperationException("This generated module requires a readable weights stream.");
                }
                var parameterless = moduleType.GetConstructor(Type.EmptyTypes);
                var nameConstructor = moduleType.GetConstructor([typeof(string)]);
                instance = parameterless is not null
                    ? parameterless.Invoke(null)
                    : nameConstructor?.Invoke([moduleType.Name]);
            }
        }

        return instance as global::TorchSharp.torch.nn.Module
            ?? throw new InvalidOperationException("The generated TorchSharp module could not be instantiated.");
    }

    private static string[] GetContractNames<TAttribute>(Type moduleType) where TAttribute : Attribute
    {
        var attributeType = typeof(TAttribute);
        return moduleType.GetCustomAttributes(attributeType, inherit: true)
            .Select(attribute => (string?)attributeType.GetProperty("Name")?.GetValue(attribute))
            .Where(static name => !string.IsNullOrWhiteSpace(name))
            .Cast<string>()
            .ToArray();
    }

    private static IEnumerable<MetadataReference> GetMetadataReferences()
    {
        var pathsByAssemblyName = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var trustedAssemblies = (string?)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES");
        if (trustedAssemblies is not null)
        {
            foreach (var path in trustedAssemblies.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
            {
                pathsByAssemblyName.TryAdd(Path.GetFileNameWithoutExtension(path), path);
            }
        }
        foreach (var assembly in AppDomain.CurrentDomain.GetAssemblies())
        {
            if (!assembly.IsDynamic
                && AssemblyLoadContext.GetLoadContext(assembly) == AssemblyLoadContext.Default
                && !string.IsNullOrWhiteSpace(assembly.Location)
                && assembly.GetName().Name is { } name)
            {
                pathsByAssemblyName.TryAdd(name, assembly.Location);
            }
        }
        foreach (var path in pathsByAssemblyName.Values)
        {
            yield return MetadataReference.CreateFromFile(path);
        }
    }

    private static Assembly? ResolveFromDefaultContext(AssemblyLoadContext context, AssemblyName name)
    {
        return AssemblyLoadContext.Default.Assemblies.FirstOrDefault(assembly =>
            string.Equals(assembly.GetName().Name, name.Name, StringComparison.Ordinal));
    }

    internal static object? InvokeUnwrapped(MethodInfo method, object target, object?[] arguments)
    {
        try
        {
            return method.Invoke(target, arguments);
        }
        catch (TargetInvocationException exception) when (exception.InnerException is not null)
        {
            ExceptionDispatchInfo.Capture(exception.InnerException).Throw();
            throw;
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static WeakReference? DisposeModuleAndUnload(
        global::TorchSharp.torch.nn.Module? module,
        AssemblyLoadContext? loadContext
    )
    {
        module?.Dispose();
        if (loadContext is null)
        {
            return null;
        }
        var reference = new WeakReference(loadContext);
        loadContext.Unload();
        return reference;
    }

    private static CompilerDiagnostic ToCompilerDiagnostic(Diagnostic diagnostic)
    {
        var severity = diagnostic.Severity == DiagnosticSeverity.Error
            ? CompilerDiagnosticSeverity.Error
            : CompilerDiagnosticSeverity.Warning;
        return new CompilerDiagnostic(
            code: $"DYNAMIC_{diagnostic.Id}",
            message: diagnostic.ToString(),
            stage: CompilerDiagnosticStage.Emit,
            severity: severity
        );
    }

    private static CompilerDiagnostic Error(string message)
    {
        var result = new CompilerDiagnostic(
            code: CompilerDiagnosticCodes.InvalidSource,
            message: message,
            stage: CompilerDiagnosticStage.Emit,
            severity: CompilerDiagnosticSeverity.Error
        );

        return result;
    }
}

/// <summary>Specifies module type and input/output names when source artifacts do not declare tensor contract attributes.</summary>
public sealed class TorchSharpModuleCompilationOptions
{
    /// <summary>Gets or sets the fully qualified generated module type name.</summary>
    public string? ModuleTypeName { get; set; }

    /// <summary>Gets or sets ordered input tensor names. When omitted, module contract attributes are used.</summary>
    public IReadOnlyList<string>? InputNames { get; set; }

    /// <summary>Gets or sets ordered output tensor names. When omitted, module contract attributes are used.</summary>
    public IReadOnlyList<string>? OutputNames { get; set; }
}

/// <summary>A dynamically compiled TorchSharp module with named tensor inputs and outputs.</summary>
public sealed class CompiledTorchModule : IDisposable
{
    private global::TorchSharp.torch.nn.Module? _module;
    private AssemblyLoadContext? _loadContext;
    private string? _assemblyPath;
    private readonly string[] _inputNames;
    private readonly string[] _outputNames;
    private MethodInfo? _forward;
    private bool _disposed;

    internal CompiledTorchModule(
        global::TorchSharp.torch.nn.Module module,
        AssemblyLoadContext loadContext,
        string assemblyPath,
        string[] inputNames,
        string[] outputNames
    )
    {
        _module = module;
        _loadContext = loadContext;
        _assemblyPath = assemblyPath;
        _inputNames = inputNames;
        _outputNames = outputNames;
    }

    /// <summary>Gets the model's ordered input names.</summary>
    public IReadOnlyList<string> InputNames => Array.AsReadOnly(_inputNames);

    /// <summary>Gets the model's ordered output names.</summary>
    public IReadOnlyList<string> OutputNames => Array.AsReadOnly(_outputNames);

    /// <summary>Runs the module with named tensor inputs and returns named output tensors.</summary>
    public IReadOnlyDictionary<string, global::TorchSharp.torch.Tensor> Forward(
        IReadOnlyDictionary<string, global::TorchSharp.torch.Tensor> inputs
    )
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(inputs);
        var missing = _inputNames.Where(name => !inputs.ContainsKey(name)).ToArray();
        var unexpected = inputs.Keys.Where(name => !_inputNames.Contains(name, StringComparer.Ordinal)).ToArray();
        if (missing.Length > 0 || unexpected.Length > 0)
        {
            throw new ArgumentException(
                $"Input names do not match the module contract. Missing: [{string.Join(", ", missing)}]. Unexpected: [{string.Join(", ", unexpected)}].",
                nameof(inputs));
        }

        var method = _forward ??= GetModule().GetType().GetMethods(BindingFlags.Instance | BindingFlags.Public)
            .Single(candidate => candidate.Name == "forward" && candidate.GetParameters().Length == _inputNames.Length);
        var arguments = _inputNames.Select(name => (object)inputs[name]).ToArray();
        var result = TorchSharpModuleCompiler.InvokeUnwrapped(method, GetModule(), arguments);
        if (_outputNames.Length == 1)
        {
            if (result is not global::TorchSharp.torch.Tensor tensor)
            {
                throw new InvalidOperationException("The generated module returned a non-tensor output.");
            }
            return new Dictionary<string, global::TorchSharp.torch.Tensor>(StringComparer.Ordinal)
            {
                [_outputNames[0]] = tensor,
            };
        }

        if (result is not ITuple tuple || tuple.Length != _outputNames.Length)
        {
            throw new InvalidOperationException("The generated module returned an output tuple that does not match its contract.");
        }
        var outputs = new Dictionary<string, global::TorchSharp.torch.Tensor>(StringComparer.Ordinal);
        for (var index = 0; index < _outputNames.Length; index++)
        {
            if (tuple[index] is not global::TorchSharp.torch.Tensor output)
            {
                throw new InvalidOperationException($"Output '{_outputNames[index]}' is not a TorchSharp tensor.");
            }
            outputs.Add(_outputNames[index], output);
        }
        return outputs;
    }

    /// <summary>Sets the module to training mode and returns this wrapper.</summary>
    public CompiledTorchModule Train()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        GetModule().train();
        return this;
    }

    /// <summary>Sets the module to evaluation mode and returns this wrapper.</summary>
    public CompiledTorchModule Eval()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        GetModule().eval();
        return this;
    }

    /// <summary>Gets the module's parameters for use with TorchSharp optimizers.</summary>
    public IEnumerable<global::TorchSharp.Modules.Parameter> Parameters()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GetModule().parameters();
    }

    /// <summary>Exports the current module state using explicit tensor contracts.</summary>
    public OnnxModel ExportOnnxModel(
        IReadOnlyDictionary<string, OnnxTensorType> inputs,
        IReadOnlyDictionary<string, OnnxTensorType> outputs,
        OnnxModelCreationOptions options
    )
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return GetModule().ExportOnnxModel(inputs, outputs, options);
    }

    /// <summary>Disposes the module and unloads its collectible compilation context.</summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        var module = _module;
        var loadContext = _loadContext;
        var assemblyPath = _assemblyPath;
        _module = null;
        _loadContext = null;
        _assemblyPath = null;
        _forward = null;
        var unloadReference = TorchSharpModuleCompiler.DisposeModuleAndUnload(module, loadContext);
        module = null;
        loadContext = null;
        if (assemblyPath is not null)
        {
            TorchSharpModuleCompiler.TryDeleteAssemblyFile(assemblyPath, unloadReference);
        }
    }

    private global::TorchSharp.torch.nn.Module GetModule()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _module ?? throw new ObjectDisposedException(nameof(CompiledTorchModule));
    }
}
