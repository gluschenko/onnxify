using System.Collections;
using System.Reflection;
using Onnxify;
using Onnxify.Compiler.Operators;
using Onnxify.Abstractions.Helpers;
using Onnxify.Helpers;

namespace Onnxify.Compiler;

/// <summary>
/// Public compiler session for the ONNX frontend and backend.
/// </summary>
public sealed class OnnxCompilerSession : IOnnxCompilerSession
{
    /// <inheritdoc />
    public CompilerResult<ICompilerTree> CreateTree(ICompilerSource source)
    {
        CompilerStructural.RequireNotNull(source, nameof(source));

        if (source is not OnnxCompilerSource onnxSource)
        {
            return CompilerResult<ICompilerTree>.Failure(
            [
                new CompilerDiagnostic(
                    code: CompilerDiagnosticCodes.Unsupported,
                    message: $"The ONNX compiler session cannot import source kind '{source.Kind}'.",
                    stage: CompilerDiagnosticStage.Parse,
                    severity: CompilerDiagnosticSeverity.Error),
            ]);
        }

        var importResult = OnnxCompilerFrontend.Import(
            onnxSource.Model,
            onnxSource.Document);
        var resultTree = CompilerResultMapper.Map(
            source: importResult,
            projection: static computationTree => (ICompilerTree)computationTree,
            missingValueStage: CompilerDiagnosticStage.Normalize,
            missingValueMessage: "The ONNX frontend reported success without producing a computation tree.");
        return resultTree;
    }

    /// <inheritdoc />
    public CompilerResult<OnnxModel> Generate(
        ICompilerTree tree,
        OnnxModelCompilerSink sink
    )
    {
        CompilerStructural.RequireNotNull(tree, nameof(tree));
        CompilerStructural.RequireNotNull(sink, nameof(sink));

        if (tree is not CompilerComputationTree computationTree)
        {
            return CompilerResult<OnnxModel>.Failure(
            [
                new CompilerDiagnostic(
                    code: CompilerDiagnosticCodes.Unsupported,
                    message: "The ONNX backend requires a CompilerComputationTree.",
                    stage: CompilerDiagnosticStage.Emit,
                    severity: CompilerDiagnosticSeverity.Error),
            ]);
        }

        return OnnxCompilerBackend.EmitModel(computationTree);
    }

    /// <inheritdoc />
    public CompilerResult<OnnxGraph> Generate(ICompilerTree tree, OnnxCompilerSink sink)
    {
        CompilerStructural.RequireNotNull(tree, nameof(tree));
        CompilerStructural.RequireNotNull(sink, nameof(sink));
        if (tree is not CompilerComputationTree computationTree)
        {
            return CompilerResult<OnnxGraph>.Failure(
            [
                new CompilerDiagnostic(
                    code: CompilerDiagnosticCodes.Unsupported,
                    message: "The ONNX backend requires a CompilerComputationTree.",
                    stage: CompilerDiagnosticStage.Emit,
                    severity: CompilerDiagnosticSeverity.Error),
            ]);
        }

        return CompilerResultMapper.Map(
            source: OnnxCompilerBackend.EmitModel(computationTree),
            projection: static model => model.Graph,
            missingValueStage: CompilerDiagnosticStage.Emit,
            missingValueMessage: "The ONNX backend reported success without producing a model.");
    }
}

/// <summary>Convenience entry points for ONNX compiler operations.</summary>
public static class Compiler
{
    /// <summary>Exports an opaque consumer module through registered module exporters.</summary>
    public static CompilerResult<CompilerComputationTree> CreateTreeFromModule(
        object module,
        CompilerOptions options
    )
    {
        CompilerStructural.RequireNotNull(module, nameof(module));
        CompilerStructural.RequireNotNull(options, nameof(options));
        var handlers = options.Extensions.Get<ICompilerModuleExporter>();
        CompilerResult<CompilerComputationTree>? result = null;
        var delegatedWithOptions = false;
        if (handlers.Count > 0 && handlers.Count(x => x.Priority == handlers[0].Priority) > 1)
        {
            result = ExtensionAmbiguity(options, $"Multiple {nameof(ICompilerModuleExporter)} handlers have priority {handlers[0].Priority}.");
        }
        else
        {
            foreach (var handler in handlers)
            {
                try
                {
                    if (handler.TryExport(module, out var source) && source is not null)
                    {
                        result = source switch
                        {
                            CSharpTorchSharpSource csharp => DelegateTorchSharp(csharp),
                            OnnxCompilerSource onnx => DelegateOnnx(onnx),
                            _ => CompilerResult<CompilerComputationTree>.Failure([new CompilerDiagnostic(
                                CompilerDiagnosticCodes.Unsupported,
                                $"Module exporter returned unsupported source kind '{source.Kind}'.",
                                CompilerDiagnosticStage.Parse,
                                CompilerDiagnosticSeverity.Error)]),
                        };
                        break;
                    }
                }
                catch (Exception exception)
                {
                    var diagnostic = ExtensionFailure(options, exception);
                    if (options.ErrorMode == CompilerErrorMode.Strict)
                    {
                        result = CompilerResult<CompilerComputationTree>.Failure([diagnostic]);
                        break;
                    }

                    options.Report([diagnostic]);
                }
            }
        }

        result ??= CompilerResult<CompilerComputationTree>.Failure([new CompilerDiagnostic(
            CompilerDiagnosticCodes.Unsupported,
            "No registered module exporter accepted the supplied module.",
            CompilerDiagnosticStage.Parse,
            CompilerDiagnosticSeverity.Error)]);
        return delegatedWithOptions ? result : options.Observe(result);

        CompilerResult<CompilerComputationTree> DelegateTorchSharp(CSharpTorchSharpSource source)
        {
            delegatedWithOptions = true;
            return CreateTreeFromTorchSharp(source, options);
        }

        CompilerResult<CompilerComputationTree> DelegateOnnx(OnnxCompilerSource source)
        {
            delegatedWithOptions = true;
            return CreateTreeFromOnnx(source.Model, source.Document, options);
        }
    }

    /// <summary>Collects metadata using registered compiler metadata providers in priority order.</summary>
    public static IReadOnlyDictionary<string, string> GetMetadata(
        ICompilerSource source,
        CompilerOptions options
    )
    {
        CompilerStructural.RequireNotNull(source, nameof(source));
        CompilerStructural.RequireNotNull(options, nameof(options));
        var handlers = options.Extensions.Get<ICompilerMetadataProvider>();
        if (handlers.Count > 0 && handlers.Count(x => x.Priority == handlers[0].Priority) > 1)
        {
            var diagnostic = new CompilerDiagnostic(CompilerDiagnosticCodes.Ambiguous,
                "Multiple metadata providers have the same highest priority.", CompilerDiagnosticStage.Analyze,
                options.ErrorMode == CompilerErrorMode.Strict ? CompilerDiagnosticSeverity.Error : CompilerDiagnosticSeverity.Warning);
            options.Report([diagnostic]);
            return new Dictionary<string, string>();
        }

        foreach (var handler in handlers)
        {
            try
            {
                if (handler.TryProvideMetadata(source, out var metadata))
                {
                    return metadata.ToDictionary(
                        static pair => pair.Key,
                        static pair => pair.Value,
                        StringComparer.Ordinal);
                }
            }
            catch (Exception exception)
            {
                options.Report([ExtensionFailure(options, exception)]);
                if (options.ErrorMode == CompilerErrorMode.Strict)
                {
                    break;
                }
            }
        }

        return new Dictionary<string, string>();
    }

    /// <summary>Imports C# TorchSharp source into the shared compiler tree.</summary>
    public static CompilerResult<CompilerComputationTree> CreateTreeFromTorchSharp(
        CSharpTorchSharpSource source
    )
    {
        CompilerStructural.RequireNotNull(source, nameof(source));
        var result = new CSharpCompilerSession().CreateTree(source);
        if (!result.IsSuccess)
        {
            return CompilerResult<CompilerComputationTree>.Failure(result.Diagnostics);
        }

        if (result.Value is not CompilerComputationTree computationTree)
        {
            return CompilerResult<CompilerComputationTree>.Failure(
                result.Diagnostics.Append(new CompilerDiagnostic(
                    code: CompilerDiagnosticCodes.InvalidSource,
                    message: "The C# frontend reported success without producing a computation tree.",
                    stage: CompilerDiagnosticStage.Analyze,
                    severity: CompilerDiagnosticSeverity.Error)));
        }

        var treeResult = CompilerResult<CompilerComputationTree>.Success(computationTree, result.Diagnostics);
        return treeResult;
    }

    /// <summary>Imports TorchSharp source using registered compiler extensions and observation options.</summary>
    public static CompilerResult<CompilerComputationTree> CreateTreeFromTorchSharp(
        CSharpTorchSharpSource source,
        CompilerOptions options
    )
    {
        CompilerStructural.RequireNotNull(source, nameof(source));
        CompilerStructural.RequireNotNull(options, nameof(options));
        var result = TryExtensionTree<ICompilerSourceScanner>(source, options, static (extension, input) => extension.Scan(input))
            ?? TryExtensionTree<ICompilerMethodLowering>(source, options, static (extension, input) => extension.Lower(input))
            ?? (source.Module is not null && !options.EnableRuntimeReflection
                ? CompilerResult<CompilerComputationTree>.Failure([new CompilerDiagnostic(
                    CompilerDiagnosticCodes.Unsupported,
                    "Runtime metadata reflection is disabled, but this source requires a compiled module descriptor.",
                    CompilerDiagnosticStage.Parse,
                    CompilerDiagnosticSeverity.Error)])
                : CreateTreeFromTorchSharp(source));
        return options.Observe(result);
    }

    /// <summary>Generates compiler-owned C# TorchSharp module source.</summary>
    public static CompilerResult<IFile[]> GenerateSourceCode(
        CompilerComputationTree tree,
        CompilerCSharpGenerationOptions? options = null
    )
    {
        CompilerStructural.RequireNotNull(tree, nameof(tree));
        var result = CSharpCompilerBackend.Generate(tree, options);
        return result;
    }

    /// <summary>Generates C# using registered compiler extensions and observation options.</summary>
    public static CompilerResult<IFile[]> GenerateSourceCode(
        CompilerComputationTree tree,
        CompilerCSharpGenerationOptions? generationOptions,
        CompilerOptions compilerOptions
    )
    {
        CompilerStructural.RequireNotNull(tree, nameof(tree));
        CompilerStructural.RequireNotNull(compilerOptions, nameof(compilerOptions));
        var extensionResult = TryExtensionPrint(tree, CompilerTargetKind.CSharp, compilerOptions);
        var result = extensionResult is CompilerResult<object> printed && printed.Value is string source
            ? CompilerResult<IFile[]>.Success([new SourceCodeFile(generationOptions?.SourceFileName ?? "GeneratedTorchModule.cs", source)], printed.Diagnostics)
            : extensionResult is CompilerResult<object> failed && !failed.IsSuccess
                ? CompilerResult<IFile[]>.Failure(failed.Diagnostics)
                : GenerateSourceCode(tree, generationOptions);
        return compilerOptions.Observe(result);
    }

    /// <summary>Imports an in-memory ONNX model into the shared compiler tree.</summary>
    public static CompilerResult<CompilerComputationTree> CreateTreeFromOnnx(
        OnnxModel model,
        string? document = null
    )
    {
        return new OnnxCompilerSession().CreateTreeTyped(
            new OnnxCompilerSource(model, document));
    }

    /// <summary>Imports an ONNX model using compiler extensions and observation options.</summary>
    public static CompilerResult<CompilerComputationTree> CreateTreeFromOnnx(
        OnnxModel model,
        string? document,
        CompilerOptions options
    )
    {
        CompilerStructural.RequireNotNull(model, nameof(model));
        CompilerStructural.RequireNotNull(options, nameof(options));
        var source = new OnnxCompilerSource(model, document);
        var result = TryExtensionTree<ICompilerSourceScanner>(source, options, static (extension, input) => extension.Scan(input))
            ?? TryExtensionTree<ICompilerMethodLowering>(source, options, static (extension, input) => extension.Lower(input))
            ?? CreateTreeFromOnnx(model, document);
        return options.Observe(result);
    }

    private static CompilerResult<CompilerComputationTree>? TryExtensionTree<TExtension>(
        ICompilerSource source,
        CompilerOptions options,
        Func<TExtension, ICompilerSource, CompilerResult<CompilerComputationTree>?> invoke
    ) where TExtension : class, ICompilerExtension
    {
        var handlers = options.Extensions.Get<TExtension>();
        if (handlers.Count == 0)
        {
            return null;
        }

        var highestPriority = handlers[0].Priority;
        var candidates = handlers.Where(handler => handler.Priority == highestPriority).ToArray();
        if (candidates.Length > 1)
        {
            return ExtensionAmbiguity(options, $"Multiple {typeof(TExtension).Name} handlers have priority {highestPriority}.");
        }

        foreach (var handler in handlers)
        {
            try
            {
                var result = invoke(handler, source);
                if (result is not null)
                {
                    return result;
                }
            }
            catch (Exception exception)
            {
                var diagnostic = ExtensionFailure(options, exception);
                if (options.ErrorMode == CompilerErrorMode.Strict)
                {
                    return CompilerResult<CompilerComputationTree>.Failure([diagnostic]);
                }

                options.Report([diagnostic]);
            }
        }

        return null;
    }

    private static CompilerResult<object>? TryExtensionPrint(
        CompilerComputationTree tree,
        CompilerTargetKind target,
        CompilerOptions options
    )
    {
        var handlers = options.Extensions.Get<ICompilerOutputPrinter>();
        if (handlers.Count == 0)
        {
            return null;
        }

        if (handlers.Count(x => x.Priority == handlers[0].Priority) > 1)
        {
            var diagnostic = new CompilerDiagnostic(CompilerDiagnosticCodes.Ambiguous,
                "Multiple output printers have the same highest priority; the built-in printer will be used.",
                CompilerDiagnosticStage.Emit,
                options.ErrorMode == CompilerErrorMode.Strict ? CompilerDiagnosticSeverity.Error : CompilerDiagnosticSeverity.Warning);
            if (options.ErrorMode == CompilerErrorMode.Strict)
            {
                return CompilerResult<object>.Failure([diagnostic]);
            }

            options.Report([diagnostic]);
            return null;
        }

        foreach (var handler in handlers)
        {
            try
            {
                var result = handler.Print(tree, target);
                if (result is not null)
                {
                    return result;
                }
            }
            catch (Exception exception)
            {
                var diagnostic = ExtensionFailure(options, exception);
                if (options.ErrorMode == CompilerErrorMode.Strict)
                {
                    return CompilerResult<object>.Failure([diagnostic]);
                }

                options.Report([diagnostic]);
            }
        }

        return null;
    }

    private static CompilerResult<CompilerComputationTree>? ExtensionAmbiguity(CompilerOptions options, string message)
    {
        var diagnostic = new CompilerDiagnostic(CompilerDiagnosticCodes.Ambiguous, message,
            CompilerDiagnosticStage.Analyze,
            options.ErrorMode == CompilerErrorMode.Strict ? CompilerDiagnosticSeverity.Error : CompilerDiagnosticSeverity.Warning);
        if (options.ErrorMode == CompilerErrorMode.Strict)
        {
            return CompilerResult<CompilerComputationTree>.Failure([diagnostic]);
        }

        options.Report([diagnostic]);
        return null;
    }

    private static CompilerDiagnostic ExtensionFailure(CompilerOptions options, Exception exception)
    {
        return new CompilerDiagnostic(CompilerDiagnosticCodes.Unsupported,
            $"Compiler extension failed: {exception.Message}", CompilerDiagnosticStage.Analyze,
            options.ErrorMode == CompilerErrorMode.Strict ? CompilerDiagnosticSeverity.Error : CompilerDiagnosticSeverity.Warning);
    }

    /// <summary>Loads and imports an ONNX model from a file.</summary>
    public static CompilerResult<CompilerComputationTree> CreateTreeFromOnnx(
        string path,
        OnnxModelBaseOptions? options = null
    )
    {
        try
        {
            return CreateTreeFromOnnx(
                OnnxModel.FromFile(path, EnsureUntyped(options)),
                Path.GetFullPath(path));
        }
        catch (Exception exception)
        {
            return OnnxCompilerFrontend.Failure<CompilerComputationTree>(
                CompilerDiagnosticCodes.InvalidSource,
                $"The ONNX file could not be loaded: {exception.Message}",
                CompilerDiagnosticStage.Parse,
                Path.GetFullPath(path));
        }
    }

    /// <summary>Loads and imports an ONNX model from a stream.</summary>
    public static CompilerResult<CompilerComputationTree> CreateTreeFromOnnx(
        Stream stream,
        OnnxModelBaseOptions? options = null,
        string? document = null
    )
    {
        try
        {
            return CreateTreeFromOnnx(
                OnnxModel.FromStream(stream, EnsureUntyped(options)),
                document ?? "<memory>");
        }
        catch (Exception exception)
        {
            return OnnxCompilerFrontend.Failure<CompilerComputationTree>(
                CompilerDiagnosticCodes.InvalidSource,
                $"The ONNX stream could not be loaded: {exception.Message}",
                CompilerDiagnosticStage.Parse,
                document ?? "<memory>");
        }
    }

    /// <summary>Asynchronously loads and imports an ONNX model from a file.</summary>
    public static async Task<CompilerResult<CompilerComputationTree>> CreateTreeFromOnnxAsync(
        string path,
        OnnxModelBaseOptions? options = null,
        CancellationToken cancellationToken = default
    )
    {
        try
        {
            var model = await OnnxModel.FromFileAsync(
                path,
                EnsureUntyped(options),
                cancellationToken);
            return CreateTreeFromOnnx(model, Path.GetFullPath(path));
        }
        catch (Exception exception)
        {
            return OnnxCompilerFrontend.Failure<CompilerComputationTree>(
                CompilerDiagnosticCodes.InvalidSource,
                $"The ONNX file could not be loaded: {exception.Message}",
                CompilerDiagnosticStage.Parse,
                Path.GetFullPath(path));
        }
    }

    /// <summary>Asynchronously loads and imports an ONNX model from a stream.</summary>
    public static async Task<CompilerResult<CompilerComputationTree>> CreateTreeFromOnnxAsync(
        Stream stream,
        OnnxModelBaseOptions? options = null,
        string? document = null,
        CancellationToken cancellationToken = default
    )
    {
        try
        {
            var model = await OnnxModel.FromStreamAsync(
                stream,
                EnsureUntyped(options),
                cancellationToken);
            var result = CreateTreeFromOnnx(model, document ?? "<memory>");
            return result;
        }
        catch (Exception exception)
        {
            var result = OnnxCompilerFrontend.Failure<CompilerComputationTree>(
                CompilerDiagnosticCodes.InvalidSource,
                $"The ONNX stream could not be loaded: {exception.Message}",
                CompilerDiagnosticStage.Parse,
                document ?? "<memory>");
            return result;
        }
    }

    /// <summary>Emits a complete ONNX model from the shared compiler tree.</summary>
    public static CompilerResult<OnnxModel> GenerateOnnx(
        CompilerComputationTree tree,
        OnnxModelCreationOptions? options = null
    )
    {
        CompilerStructural.RequireNotNull(tree, nameof(tree));
        var result = OnnxCompilerBackend.EmitModel(tree, options);
        return result;
    }

    /// <summary>Emits ONNX through registered compiler printers and observation options.</summary>
    public static CompilerResult<OnnxModel> GenerateOnnx(
        CompilerComputationTree tree,
        OnnxModelCreationOptions? generationOptions,
        CompilerOptions compilerOptions
    )
    {
        CompilerStructural.RequireNotNull(tree, nameof(tree));
        CompilerStructural.RequireNotNull(compilerOptions, nameof(compilerOptions));
        var extensionResult = TryExtensionPrint(tree, CompilerTargetKind.OnnxModel, compilerOptions);
        CompilerResult<OnnxModel> result;
        if (extensionResult is CompilerResult<object> printed && printed.Value is OnnxModel model)
        {
            result = CompilerResult<OnnxModel>.Success(model, printed.Diagnostics);
        }
        else if (extensionResult is CompilerResult<object> failed && !failed.IsSuccess)
        {
            result = CompilerResult<OnnxModel>.Failure(failed.Diagnostics);
        }
        else
        {
            result = GenerateOnnx(tree, generationOptions);
        }

        return compilerOptions.Observe(result);
    }

    /// <summary>Emits only the graph from the shared compiler tree.</summary>
    public static CompilerResult<OnnxGraph> GenerateOnnxGraph(
        CompilerComputationTree tree,
        OnnxModelCreationOptions? options = null
    )
    {
        var model = GenerateOnnx(tree, options);
        var result = CompilerResultMapper.Map(
            source: model,
            projection: static onnxModel => onnxModel.Graph,
            missingValueStage: CompilerDiagnosticStage.Emit,
            missingValueMessage: "The ONNX backend reported success without producing a model.");
        return result;
    }

    /// <summary>Emits an ONNX graph through registered compiler printers and observation options.</summary>
    public static CompilerResult<OnnxGraph> GenerateOnnxGraph(
        CompilerComputationTree tree,
        OnnxModelCreationOptions? generationOptions,
        CompilerOptions compilerOptions
    )
    {
        CompilerStructural.RequireNotNull(tree, nameof(tree));
        CompilerStructural.RequireNotNull(compilerOptions, nameof(compilerOptions));
        var extensionResult = TryExtensionPrint(tree, CompilerTargetKind.OnnxGraph, compilerOptions);
        CompilerResult<OnnxGraph> result;
        if (extensionResult is CompilerResult<object> printed && printed.Value is OnnxGraph graph)
        {
            result = CompilerResult<OnnxGraph>.Success(graph, printed.Diagnostics);
        }
        else if (extensionResult is CompilerResult<object> failed && !failed.IsSuccess)
        {
            result = CompilerResult<OnnxGraph>.Failure(failed.Diagnostics);
        }
        else
        {
            var model = GenerateOnnx(tree, generationOptions);
            result = CompilerResultMapper.Map(
                source: model,
                projection: static onnxModel => onnxModel.Graph,
                missingValueStage: CompilerDiagnosticStage.Emit,
                missingValueMessage: "The ONNX backend reported success without producing a model.");
        }

        return compilerOptions.Observe(result);
    }

    private static OnnxModelBaseOptions EnsureUntyped(OnnxModelBaseOptions? options)
    {
        options ??= new OnnxModelBaseOptions();
        options.NodeTypeResolutionStrategy = NodeTypeResolutionStrategy.PreserveUntyped;
        return options;
    }
}

internal static class OnnxCompilerSessionExtensions
{
    public static CompilerResult<CompilerComputationTree> CreateTreeTyped(
        this OnnxCompilerSession session,
        OnnxCompilerSource source
    )
    {
        var sourceResult = session.CreateTree(source);
        var treeResult = CompilerResultMapper.Map(
            source: sourceResult,
            projection: static compilerTree => (CompilerComputationTree)compilerTree,
            missingValueStage: CompilerDiagnosticStage.Normalize,
            missingValueMessage: "The ONNX frontend reported success without producing a computation tree.");
        return treeResult;
    }
}

internal sealed class CompilerConversionException : Exception
{
    public CompilerConversionException(string code, string message)
        : base(message)
    {
        Code = code;
    }

    public string Code { get; }
}

internal static class OnnxCompilerFrontend
{
    /// <summary>
    /// Converts the ONNX model envelope and graph into the compiler computation tree.
    /// Normalization errors are collected as diagnostics and prevent a partially built tree from being returned as a successful result.
    /// </summary>
    public static CompilerResult<CompilerComputationTree> Import(
        OnnxModel model,
        string? document
    )
    {
        CompilerStructural.RequireNotNull(model, nameof(model));

        var diagnostics = new List<CompilerDiagnostic>();
        try
        {
            var opsetImports = model.OpsetImport
                .Select(static x => new CompilerOpsetImport(x.Domain, x.Version))
                .ToArray();
            var tree = ImportGraph(
                graph: model.Graph,
                document: document ?? "<memory>",
                diagnostics: diagnostics,
                outerValues: null,
                caller: null,
                includeEnvelope: true,
                model: model,
                opsetImports: opsetImports);

            var result = new CompilerResult<CompilerComputationTree>(tree, diagnostics);
            return result;
        }
        catch (CompilerConversionException exception)
        {
            diagnostics.Add(new CompilerDiagnostic(
                code: exception.Code,
                message: exception.Message,
                stage: CompilerDiagnosticStage.Normalize,
                severity: CompilerDiagnosticSeverity.Error));
            return CompilerResult<CompilerComputationTree>.Failure(diagnostics);
        }
        catch (Exception exception)
        {
            diagnostics.Add(new CompilerDiagnostic(
                code: CompilerDiagnosticCodes.InvalidSource,
                message: $"The ONNX graph could not be converted: {exception.Message}",
                stage: CompilerDiagnosticStage.Normalize,
                severity: CompilerDiagnosticSeverity.Error));
            return CompilerResult<CompilerComputationTree>.Failure(diagnostics);
        }
    }

    public static CompilerResult<T> Failure<T>(
        string code,
        string message,
        CompilerDiagnosticStage stage,
        string document
    )
    {
        return CompilerResult<T>.Failure(
        [
            new CompilerDiagnostic(
                code: code,
                message: message,
                stage: stage,
                severity: CompilerDiagnosticSeverity.Error,
                span: new CompilerSourceSpan(
                    kind: CompilerSourceSpanKind.Onnx,
                    document: document,
                    start: 0,
                    length: 0,
                    startLine: 0,
                    startColumn: 0,
                    endLine: 0,
                    endColumn: 0)),
        ]);
    }

    /// <summary>
    /// Converts an ONNX graph into a unified intermediate-representation tree, including captured values and recursively nested graph attributes.
    /// Types and state are registered before nodes so references remain valid regardless of wire metadata order.
    /// </summary>
    private static CompilerComputationTree ImportGraph(
        OnnxGraph graph,
        string document,
        List<CompilerDiagnostic> diagnostics,
        IReadOnlyDictionary<string, CompilerType>? outerValues,
        string? caller,
        bool includeEnvelope,
        OnnxModel? model,
        IReadOnlyList<CompilerOpsetImport>? opsetImports
    )
    {
        var values = new Dictionary<string, CompilerValue>(StringComparer.Ordinal);
        var stateTypes = new Dictionary<string, CompilerType>(StringComparer.Ordinal);
        var builder = new CompilerComputationTreeBuilder(graph.Name);
        builder.SetDocument(graph.Document);

        if (includeEnvelope && model is not null)
        {
            builder.SetModelEnvelope(new CompilerModelEnvelope(
                producerName: model.ProducerName,
                producerVersion: model.ProducerVersion,
                modelVersion: model.ModelVersion,
                intermediateRepresentationVersion: model.IrVersion,
                document: model.Document,
                domain: model.Domain,
                metadata: model.MetadataProps,
                opsetImports: opsetImports ?? Array.Empty<CompilerOpsetImport>()));
        }

        foreach (var metadata in graph.MetadataProps)
        {
            builder.AddMetadata(metadata.Key, metadata.Value);
        }

        foreach (var annotation in graph.QuantizationAnnotations)
        {
            builder.AddQuantizationAnnotation(new CompilerQuantizationAnnotation(
                annotation.TensorName,
                annotation.QuantParameterTensorNames));
        }

        foreach (var tensor in graph.Initializers)
        {
            var type = new CompilerTensorType(
                CompilerElementTypeMap.FromSystemType(tensor.DataType),
                tensor.Shape.Select(static x => (CompilerDimension)new CompilerFixedDimension(x)));
            var literal = ImportTensorLiteral(
                tensor: tensor,
                diagnostics: diagnostics,
                document: document,
                caller: caller);
            builder.AddStateMember(new CompilerStateMember(
                name: tensor.Name,
                kind: CompilerStateMemberKind.Initializer,
                type: type,
                value: literal,
                span: Span(document: document, ordinal: 0, nodeName: tensor.Name, operatorName: null),
                isOnnxInitializer: true));
            stateTypes[tensor.Name] = type;
        }

        foreach (var sparse in graph.SparseInitializers)
        {
            var type = new CompilerSparseTensorType(
                CompilerElementTypeMap.FromSystemType(sparse.Value.DataType),
                sparse.Shape.Select(static x => (CompilerDimension)new CompilerFixedDimension(x)));
            var literal = ImportSparseTensorLiteral(
                tensor: sparse,
                diagnostics: diagnostics,
                document: document,
                caller: caller);
            builder.AddStateMember(new CompilerStateMember(
                name: sparse.Name,
                kind: CompilerStateMemberKind.Initializer,
                type: type,
                value: literal,
                span: Span(document: document, ordinal: 0, nodeName: sparse.Name, operatorName: null),
                isOnnxInitializer: true));
            stateTypes[sparse.Name] = type;
        }

        foreach (var value in graph.Inputs)
        {
            AddValue(
                builder: builder,
                values: values,
                value: value,
                isInput: true,
                isOutput: false);
        }

        foreach (var value in graph.Outputs)
        {
            AddValue(
                builder: builder,
                values: values,
                value: value,
                isInput: false,
                isOutput: true);
        }

        foreach (var value in graph.IntermediateValues)
        {
            AddValue(
                builder: builder,
                values: values,
                value: value,
                isInput: false,
                isOutput: false);
        }

        var allEdges = graph.Nodes
            .SelectMany(node => node.Inputs.Concat(node.Outputs))
            .Select(edge => edge.Name)
            .Where(static name => !string.IsNullOrWhiteSpace(name));

        foreach (var edgeName in allEdges.Distinct(StringComparer.Ordinal))
        {
            if (values.ContainsKey(edgeName) || stateTypes.ContainsKey(edgeName))
            {
                continue;
            }

            if (outerValues is not null && outerValues.TryGetValue(edgeName, out var outerType))
            {
                builder.AddCapture(new CompilerValue(edgeName, outerType));
                values[edgeName] = new CompilerValue(edgeName, outerType);
            }
            else
            {
                var unknown = new CompilerValue(
                    edgeName,
                    new CompilerOpaqueType("onnx", "unknown-value"));
                builder.AddIntermediateValue(unknown);
                values[edgeName] = unknown;
            }
        }

        var knownTypes = values.ToDictionary(x => x.Key, x => x.Value.Type, StringComparer.Ordinal);
        foreach (var stateType in stateTypes)
        {
            knownTypes[stateType.Key] = stateType.Value;
        }

        var compositeInternalInitializers = ImportNodes(
            graph: graph,
            builder: builder,
            knownTypes: knownTypes,
            document: document,
            caller: caller,
            diagnostics: diagnostics,
            opsetImports: opsetImports ?? Array.Empty<CompilerOpsetImport>());
        builder.RemoveUnusedCompositeInitializers(compositeInternalInitializers);

        var result = builder.Build();
        return result;
    }

    /// <summary>
    /// Imports nodes in source order and normalizes attributes by name for a stable intermediate representation.
    /// Unknown ONNX operators remain generic operations and produce a warning for later backend stages.
    /// </summary>
    private static IReadOnlyCollection<string> ImportNodes(
        OnnxGraph graph,
        CompilerComputationTreeBuilder builder,
        IReadOnlyDictionary<string, CompilerType> knownTypes,
        string document,
        string? caller,
        List<CompilerDiagnostic> diagnostics,
        IReadOnlyList<CompilerOpsetImport> opsetImports
    )
    {
        var compositeInternalInitializers = new HashSet<string>(StringComparer.Ordinal);
        for (var nodeIndex = 0; nodeIndex < graph.Nodes.Count; nodeIndex++)
        {
            var node = graph.Nodes[nodeIndex];
            var nodeName = string.IsNullOrWhiteSpace(node.Name)
                ? $"__onnx_node_{nodeIndex}"
                : node.Name;
            var span = Span(
                document: document,
                ordinal: nodeIndex,
                nodeName: nodeName,
                operatorName: node.OpType);

            var subgraphContext = new CompilerOnnxSubgraphScanContext(graph, nodeIndex, span);
            if (CompilerOperatorRegistry.TryScanOnnxSubgraph(
                    subgraphContext,
                    out var compositeOperation,
                    out var consumedNodeCount)
                && compositeOperation is not null)
            {
                if (CompilerOperatorRegistry.TryGetOnnx(compositeOperation.Node, out var compositeMapping)
                    && compositeMapping is not null
                    && compositeMapping.ValidateOnnxNode(compositeOperation.Node, knownTypes) is { } compositeValidationMessage)
                {
                    diagnostics.Add(new CompilerDiagnostic(
                        code: CompilerDiagnosticCodes.Unsupported,
                        message: compositeValidationMessage,
                        stage: CompilerDiagnosticStage.Analyze,
                        severity: CompilerDiagnosticSeverity.Error,
                        span: compositeOperation.Span,
                        context: new CompilerDiagnosticContext(caller, compositeOperation.Descriptor.Name)));
                }

                builder.AddOperation(compositeOperation);
                for (var consumedIndex = nodeIndex; consumedIndex < nodeIndex + consumedNodeCount; consumedIndex++)
                {
                    foreach (var input in graph.Nodes[consumedIndex].Inputs)
                    {
                        if (graph.GetValue(input.Name) is OnnxTensor or OnnxSparseTensor)
                        {
                            compositeInternalInitializers.Add(input.Name);
                        }
                    }
                }

                nodeIndex += consumedNodeCount - 1;
                continue;
            }

            if (string.IsNullOrWhiteSpace(node.Name))
            {
                diagnostics.Add(new CompilerDiagnostic(
                    code: CompilerDiagnosticCodes.Lossy,
                    message: $"ONNX node at ordinal {nodeIndex} had no name; '{nodeName}' was synthesized.",
                    stage: CompilerDiagnosticStage.Normalize,
                    severity: CompilerDiagnosticSeverity.Warning,
                    span: span,
                    context: new CompilerDiagnosticContext(caller, node.OpType)));
            }

            var attributes = new List<CompilerAttribute>();
            foreach (var attribute in node.Attributes.OrderBy(x => x.Name, StringComparer.Ordinal))
            {
                try
                {
                    attributes.Add(new CompilerAttribute(
                        attribute.Name,
                        ImportAttributeLiteral(
                            value: attribute.GetValue(),
                            document: document,
                            ordinal: nodeIndex,
                            nodeName: nodeName,
                            operatorName: node.OpType,
                            outerValues: knownTypes,
                            diagnostics: diagnostics,
                            opsetImports: opsetImports)));
                }
                catch (CompilerConversionException exception)
                {
                    diagnostics.Add(new CompilerDiagnostic(
                        code: exception.Code,
                        message: exception.Message,
                        stage: CompilerDiagnosticStage.Normalize,
                        severity: CompilerDiagnosticSeverity.Error,
                        span: span,
                        context: new CompilerDiagnosticContext(caller, node.OpType)));
                }
            }

            var hasIdentityMapping = CompilerOperatorRegistry.TryGetOnnx(node.Domain, node.OpType, out var mapping);
            var hasMapping = CompilerOperatorRegistry.TryGetOnnx(node, out var typedMapping)
                && typedMapping is not null
                && typedMapping.Accepts(node);
            if (hasIdentityMapping && mapping is not null && !hasMapping)
            {
                diagnostics.Add(new CompilerDiagnostic(
                    code: CompilerDiagnosticCodes.Unsupported,
                    message: $"ONNX operator '{node.Domain}::{node.OpType}' ({node.GetType().Name}, inputs={node.Inputs.Count}, outputs={node.Outputs.Count}, attributes=[{string.Join(", ", node.Attributes.Select(static attribute => attribute.Name))}]) cannot be represented as generated node type '{mapping.NodeType.Name}' for mapping domain '{mapping.OnnxDomain}' with its current inputs, outputs, and attributes.",
                    stage: CompilerDiagnosticStage.Analyze,
                    severity: CompilerDiagnosticSeverity.Error,
                    span: span,
                    context: new CompilerDiagnosticContext(caller, node.OpType)));
            }

            var descriptor = typedMapping is not null && hasMapping
                ? typedMapping.Descriptor
                : new CompilerOperatorDescriptor(
                    name: node.OpType,
                    domain: node.Domain,
                    capability: CompilerOperationCapability.Unsupported,
                    constraints: [string.IsNullOrEmpty(node.Domain) ? "ai.onnx" : node.Domain]);

            if (!hasMapping)
            {
                diagnostics.Add(new CompilerDiagnostic(
                    code: CompilerDiagnosticCodes.Unsupported,
                    message: $"No semantic compiler mapping is registered for ONNX operator '{node.Domain}::{node.OpType}'; the generic operation is preserved.",
                    stage: CompilerDiagnosticStage.Analyze,
                    severity: CompilerDiagnosticSeverity.Warning,
                    span: span,
                    context: new CompilerDiagnosticContext(
                        caller: caller ?? (string.IsNullOrEmpty(graph.Name) ? "<graph>" : graph.Name),
                        callee: node.OpType)));
            }

            var sourceOpset = FindOpsetImport(opsetImports, node.Domain);
            var currentStructureCompatible = typedMapping is null
                || sourceOpset is null
                || Onnxify.OnnxNodeFactory.IsStructureCompatibleWithOpset(typedMapping.NodeType, sourceOpset.Version);

            CompilerOnnxStep operation;
            try
            {
                operation = hasMapping && typedMapping is not null && currentStructureCompatible
                    ? typedMapping.ScanOnnx(node, nodeName, span)
                    : new CompilerOnnxStep(node, descriptor, span, nodeName);
            }
            catch (CompilerConversionException exception)
            {
                diagnostics.Add(new CompilerDiagnostic(
                    code: exception.Code,
                    message: exception.Message,
                    stage: CompilerDiagnosticStage.Analyze,
                    severity: CompilerDiagnosticSeverity.Error,
                    span: span,
                    context: new CompilerDiagnosticContext(caller, node.OpType)));
                operation = new CompilerOnnxStep(
                    node,
                    new CompilerOperatorDescriptor(
                        node.OpType,
                        node.Domain,
                        CompilerOperationCapability.Unsupported),
                    span,
                    nodeName);
            }

            if (hasMapping
                && typedMapping is not null
                && typedMapping.ValidateOnnxNode(
                    typedMapping.GetNodeForAnalysis(operation.Node),
                    knownTypes) is { } validationMessage)
            {
                diagnostics.Add(new CompilerDiagnostic(
                    code: CompilerDiagnosticCodes.Unsupported,
                    message: validationMessage,
                    stage: CompilerDiagnosticStage.Analyze,
                    severity: CompilerDiagnosticSeverity.Error,
                    span: span,
                    context: new CompilerDiagnosticContext(caller, node.OpType)));
            }

            builder.AddOperation(operation);
        }

        return compositeInternalInitializers;
    }

    private static CompilerOpsetImport? FindOpsetImport(
        IReadOnlyList<CompilerOpsetImport> opsetImports,
        string domain
    )
    {
        var opsetImport = opsetImports.FirstOrDefault(x => string.Equals(x.Domain, domain, StringComparison.Ordinal));
        if (opsetImport is not null || domain is not ("" or "ai.onnx"))
        {
            return opsetImport;
        }

        return opsetImports.FirstOrDefault(static x => string.IsNullOrEmpty(x.Domain) || x.Domain == "ai.onnx");
    }

    private static void AddValue(
        CompilerComputationTreeBuilder builder,
        Dictionary<string, CompilerValue> values,
        OnnxValue value,
        bool isInput,
        bool isOutput
    )
    {
        var compilerValue = new CompilerValue(
            value.Name,
            OnnxCompilerTypeMap.FromOnnxType(value.Type));

        if (values.TryGetValue(value.Name, out var existing))
        {
            if (!existing.Type.Equals(compilerValue.Type))
            {
                throw new CompilerConversionException(
                    CompilerDiagnosticCodes.Ambiguous,
                    $"ONNX value '{value.Name}' has conflicting type metadata.");
            }
        }
        else
        {
            values.Add(value.Name, compilerValue);
            if (isInput)
            {
                builder.AddInput(compilerValue);
            }
            else if (isOutput)
            {
                builder.AddOutput(compilerValue);
            }
            else
            {
                builder.AddIntermediateValue(compilerValue);
            }

            return;
        }

        if (isInput && !builder.HasInput(value.Name))
        {
            builder.AddInput(compilerValue);
        }

        if (isOutput && !builder.HasOutput(value.Name))
        {
            builder.AddOutput(compilerValue);
        }
    }

    private static CompilerValueReference ToReference(IOnnxGraphEdge edge)
    {
        return string.IsNullOrEmpty(edge.Name)
            ? new CompilerValueReference(string.Empty, isEmptyOptional: true)
            : new CompilerValueReference(edge.Name);
    }

    private static CompilerLiteral ImportAttributeLiteral(
        object value,
        string document,
        int ordinal,
        string nodeName,
        string operatorName,
        IReadOnlyDictionary<string, CompilerType> outerValues,
        List<CompilerDiagnostic> diagnostics,
        IReadOnlyList<CompilerOpsetImport> opsetImports
    )
    {
        if (value is null)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Attribute on node '{nodeName}' has a null payload.");
        }

        if (value is OnnxTensor tensor)
        {
            return ImportTensorLiteral(
                tensor: tensor,
                diagnostics: diagnostics,
                document: document,
                caller: nodeName);
        }

        if (value is OnnxSparseTensor sparse)
        {
            return ImportSparseTensorLiteral(
                tensor: sparse,
                diagnostics: diagnostics,
                document: document,
                caller: nodeName);
        }

        if (value is OnnxGraph graph)
        {
            var nested = ImportGraph(
                graph: graph,
                document: document,
                diagnostics: diagnostics,
                outerValues: outerValues,
                caller: $"{nodeName}::{operatorName}",
                includeEnvelope: false,
                model: null,
                opsetImports: opsetImports);
            return new CompilerGraphLiteral(nested);
        }

        if (value is OnnxValueType onnxType)
        {
            return new CompilerTypeLiteral(OnnxCompilerTypeMap.FromOnnxType(onnxType));
        }

        if (value is Array array)
        {
            var items = new List<CompilerLiteral>(array.Length);
            for (var index = 0; index < array.Length; index++)
            {
                var item = array.GetValue(index);
                if (item is null)
                {
                    throw new CompilerConversionException(
                        CompilerDiagnosticCodes.InvalidSource,
                        $"ONNX attribute array for node '{nodeName}' contains a null value at index {index}.");
                }

                items.Add(ImportAttributeLiteral(
                    value: item,
                    document: document,
                    ordinal: ordinal,
                    nodeName: nodeName,
                    operatorName: operatorName,
                    outerValues: outerValues,
                    diagnostics: diagnostics,
                    opsetImports: opsetImports));
            }

            var arrayLiteral = new CompilerArrayLiteral(items, array.GetType().GetElementType()?.FullName);
            return arrayLiteral;
        }

        var result = CompilerElementTypeMap.ToLiteral(value);
        return result;
    }

    private static CompilerTensorLiteral ImportTensorLiteral(
        OnnxTensor tensor,
        List<CompilerDiagnostic> diagnostics,
        string document,
        string? caller
    )
    {
        var elementType = CompilerElementTypeMap.FromSystemType(tensor.DataType);
        var dimensions = tensor.Shape.Select(static x => (CompilerDimension)new CompilerFixedDimension(x));
        var values = tensor.Values.Select(value => value is null
            ? throw new CompilerConversionException(
                CompilerDiagnosticCodes.InvalidSource,
                $"Tensor '{tensor.Name}' contains a null payload value.")
            : CompilerElementTypeMap.ToScalarLiteral(elementType, value));

        if (tensor.DataLocation == OnnxTensor.TensorDataLocation.External)
        {
            diagnostics.Add(new CompilerDiagnostic(
                code: CompilerDiagnosticCodes.Lossy,
                message: $"Tensor '{tensor.Name}' used ONNX external data; the compiler preserves its values but not the external storage placement.",
                stage: CompilerDiagnosticStage.Normalize,
                severity: CompilerDiagnosticSeverity.Warning,
                span: Span(document: document, ordinal: 0, nodeName: caller, operatorName: null)));
        }

        var result = new CompilerTensorLiteral(elementType, dimensions, values);
        return result;
    }

    private static CompilerSparseTensorLiteral ImportSparseTensorLiteral(
        OnnxSparseTensor tensor,
        List<CompilerDiagnostic> diagnostics,
        string document,
        string? caller
    )
    {
        var dimensions = tensor.Shape.Select(static x => (CompilerDimension)new CompilerFixedDimension(x));
        var result = new CompilerSparseTensorLiteral(
            dimensions,
            ImportTensorLiteral(
                tensor: tensor.Value,
                diagnostics: diagnostics,
                document: document,
                caller: caller),
            ImportTensorLiteral(
                tensor: tensor.Indices,
                diagnostics: diagnostics,
                document: document,
                caller: caller));
        return result;
    }

    private static CompilerSourceSpan Span(
        string document,
        int ordinal,
        string? nodeName,
        string? operatorName
    )
    {
        return new CompilerSourceSpan(
            kind: CompilerSourceSpanKind.Onnx,
            document: document,
            start: ordinal,
            length: 1,
            startLine: ordinal,
            startColumn: 0,
            endLine: ordinal,
            endColumn: 1,
            nodeName: nodeName,
            operatorName: operatorName);
    }
}

internal static class OnnxCompilerBackend
{
    /// <summary>
    /// Emits a complete ONNX model from the compiler intermediate representation and validates it by reloading the serialized model.
    /// Validation covers both the intermediate-representation structure and the actual protobuf boundary of the core API.
    /// </summary>
    public static CompilerResult<OnnxModel> EmitModel(
        CompilerComputationTree tree,
        OnnxModelCreationOptions? creationOptions = null
    )
    {
        CompilerStructural.RequireNotNull(tree, nameof(tree));
        var diagnostics = new List<CompilerDiagnostic>();

        try
        {
            var envelope = tree.ModelEnvelope;
            var options = creationOptions ?? new OnnxModelCreationOptions();
            var model = OnnxModel.Create(options);

            if (envelope is not null)
            {
                model.ProducerName = envelope.ProducerName;
                model.ProducerVersion = envelope.ProducerVersion;
                model.ModelVersion = envelope.ModelVersion;
                model.IrVersion = envelope.IntermediateRepresentationVersion;
                model.Document = envelope.Document;
                model.Domain = envelope.Domain;
                model.ClearOpsetImports();
                foreach (var opset in envelope.OpsetImports)
                {
                    model.SetOpsetImport(opset.Domain, opset.Version);
                }

                foreach (var metadata in envelope.Metadata)
                {
                    model.AddMetadataProps(metadata.Key, metadata.Value);
                }
            }

            EmitGraph(
                tree: tree,
                graph: model.Graph,
                diagnostics: diagnostics,
                caller: null,
                standardOnnxOpsetVersion: envelope?.OpsetImports.FirstOrDefault(static opset => string.IsNullOrEmpty(opset.Domain))?.Version);

            if (diagnostics.Any(x => x.Severity == CompilerDiagnosticSeverity.Error))
            {
                return CompilerResult<OnnxModel>.Failure(diagnostics);
            }

            using var validationStream = new MemoryStream();
            model.Save(validationStream);
            validationStream.Position = 0;
            _ = OnnxModel.FromStream(
                validationStream,
                new OnnxModelBaseOptions
                {
                    NodeTypeResolutionStrategy = NodeTypeResolutionStrategy.PreserveUntyped,
                });

            var result = new CompilerResult<OnnxModel>(model, diagnostics);
            return result;
        }
        catch (CompilerConversionException exception)
        {
            diagnostics.Add(new CompilerDiagnostic(
                code: exception.Code,
                message: exception.Message,
                stage: CompilerDiagnosticStage.Emit,
                severity: CompilerDiagnosticSeverity.Error));
            return CompilerResult<OnnxModel>.Failure(diagnostics);
        }
        catch (Exception exception)
        {
            diagnostics.Add(new CompilerDiagnostic(
                code: CompilerDiagnosticCodes.InvalidSource,
                message: $"The compiler could not emit a valid ONNX model: {exception.Message}",
                stage: CompilerDiagnosticStage.Validate,
                severity: CompilerDiagnosticSeverity.Error));
            return CompilerResult<OnnxModel>.Failure(diagnostics);
        }
    }

    /// <summary>
    /// Creates graph values, state, and nodes in intermediate-representation order before serializing the model.
    /// A separate graph pass preserves ONNX ordering and gives nested graph literals the same backend path.
    /// </summary>
    private static void EmitGraph(
        CompilerComputationTree tree,
        OnnxGraph graph,
        List<CompilerDiagnostic> diagnostics,
        string? caller,
        long? standardOnnxOpsetVersion
    )
    {
        graph.Name = tree.Name;
        graph.Document = tree.Document;

        foreach (var metadata in tree.Metadata)
        {
            graph.AddMetadataProps(metadata.Key, metadata.Value);
        }

        foreach (var annotation in tree.QuantizationAnnotations)
        {
            var target = graph.AddQuantizationAnnotation(new OnnxQuantizationAnnotation(annotation.TensorName));
            foreach (var parameter in annotation.ParameterTensorNames)
            {
                target.SetQuantParameterTensorName(parameter.Key, parameter.Value);
            }
        }

        var definitions = tree.Inputs
            .Concat(tree.Outputs)
            // Missing ONNX value_info entries are represented as opaque compiler values.
            // They are not declarations and must not be emitted as opaque ONNX ValueInfo,
            // which can contradict types inferred by ONNX Runtime from producer operators.
            .Concat(tree.IntermediateValues.Where(static value => value.Type is not CompilerOpaqueType))
            .GroupBy(x => x.Name, StringComparer.Ordinal)
            .Select(x => x.First())
            .ToDictionary(x => x.Name, x => x, StringComparer.Ordinal);

        var onnxValues = new Dictionary<string, OnnxValue>(StringComparer.Ordinal);
        foreach (var value in definitions.Values)
        {
            var onnxType = ToGraphValueType(value.Type);
            var onnxValue = CreateOnnxValue(value.Name, onnxType);
            graph.AddValue(onnxValue);
            onnxValues.Add(value.Name, onnxValue);
        }

        foreach (var input in tree.Inputs)
        {
            graph.AddInput(onnxValues.TryGetValue(input.Name, out var inputValue)
                ? inputValue
                : throw new CompilerConversionException(
                    CompilerDiagnosticCodes.MissingReference,
                    $"Input '{input.Name}' was not registered in the emitted graph."));
        }

        foreach (var output in tree.Outputs)
        {
            graph.AddOutput(onnxValues.TryGetValue(output.Name, out var outputValue)
                ? outputValue
                : throw new CompilerConversionException(
                    CompilerDiagnosticCodes.MissingReference,
                    $"Output '{output.Name}' was not registered in the emitted graph."));
        }

        foreach (var initializer in tree.Initializers)
        {
            AddInitializer(
                graph: graph,
                initializer: initializer,
                diagnostics: diagnostics,
                caller: caller);
        }

        if (tree.Parameters.Count > 0 || tree.Buffers.Count > 0)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                "ONNX graphs cannot represent compiler parameters or buffers separately from initializers.");
        }

        if (tree.SyntaxBody is not null)
        {
            if (tree.Operations.Count != 0)
            {
                throw new CompilerConversionException(
                    CompilerDiagnosticCodes.Unsupported,
                    "C# syntax lowering cannot be mixed with pre-lowered operations in the same computation tree.");
            }

            new CSharpOnnxControlFlowLowerer(tree, graph, diagnostics, caller).Lower();
            return;
        }

        foreach (var operation in tree.Operations)
        {
            switch (operation)
            {
                case CompilerOnnxStep compilerOnnxNode:
                    EmitOnnxNode(
                        graph: graph,
                        operation: compilerOnnxNode,
                        diagnostics: diagnostics,
                        caller: caller,
                        standardOnnxOpsetVersion: standardOnnxOpsetVersion);
                    break;
                case CompilerModuleCall moduleCall:
                    EmitModuleCall(
                        graph: graph,
                        moduleCall: moduleCall,
                        blocks: tree.Blocks.ToDictionary(block => block.Name, StringComparer.Ordinal),
                        diagnostics: diagnostics,
                        caller: caller,
                        standardOnnxOpsetVersion: standardOnnxOpsetVersion,
                        callStack: []);
                    break;
                default:
                    throw new CompilerConversionException(
                        CompilerDiagnosticCodes.Unsupported,
                        $"Computation step '{operation.Name}' has no ONNX representation.");
            }
        }
    }

    private static OnnxValueType ToGraphValueType(CompilerType type)
    {
        return type is CompilerScalarType scalar
            ? new OnnxTensorType(
                CompilerElementTypeMap.ToSystemType(scalar.ElementType),
                OnnxTensorShape.Create(Array.Empty<long>()),
                string.Empty)
            : OnnxCompilerTypeMap.ToOnnxType(type);
    }

    private static void EmitModuleCall(
        OnnxGraph graph,
        CompilerModuleCall moduleCall,
        IReadOnlyDictionary<string, CompilerComputationBlock> blocks,
        List<CompilerDiagnostic> diagnostics,
        string? caller,
        long? standardOnnxOpsetVersion,
        IReadOnlyList<string> callStack
    )
    {
        if (callStack.Contains(moduleCall.TargetBlock, StringComparer.Ordinal))
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Recursive helper/module call '{moduleCall.TargetBlock}' cannot be inlined into an ONNX graph.");
        }

        if (!blocks.TryGetValue(moduleCall.TargetBlock, out var block))
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.MissingReference,
                $"Module call '{moduleCall.Name}' references missing block '{moduleCall.TargetBlock}'.");
        }

        if (block.Inputs.Count != moduleCall.Arguments.Count || block.Outputs.Count != moduleCall.Outputs.Count)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Module call '{moduleCall.Name}' has input or output bindings that do not match block '{block.Name}'.");
        }

        var bindings = block.Inputs
            .Select((input, index) => new KeyValuePair<string, CompilerExpression>(input.Name, moduleCall.Arguments[index]))
            .ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal);
        var returns = FindReturns(block.Body, bindings);
        if (returns.Count != block.Outputs.Count)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Block '{block.Name}' does not return the declared number of values.");
        }

        var nestedCallStack = callStack.Append(block.Name).ToArray();
        for (var index = 0; index < returns.Count; index++)
        {
            var output = moduleCall.Outputs[index];
            var expression = ResolveExpression(returns[index], bindings);
            if (expression is CompilerReferenceExpression reference)
            {
                graph.Identity(
                    name: $"{moduleCall.Name}__identity{index}",
                    options: new IdentityInputOutputOptions
                    {
                        Input = new OnnxEdge(reference.Name),
                        Output = new OnnxEdge(output.Name),
                    });
                continue;
            }

            if (expression is not CompilerInvocationExpression invocation)
            {
                throw new CompilerConversionException(
                    CompilerDiagnosticCodes.Unsupported,
                    $"Block '{block.Name}' returns an expression that cannot be lowered to ONNX.");
            }

            if (CompilerOperatorRegistry.TryGetTorchSharpCall(invocation.Target, out var mapping, out var receiver)
                && mapping is not null)
            {
                EmitMappedInvocation(
                    graph: graph,
                    name: $"{moduleCall.Name}__{mapping.OnnxName.ToLowerInvariant()}{index}",
                    output: output,
                    invocation: invocation,
                    mapping: mapping,
                    receiver: receiver,
                    bindings: bindings,
                    diagnostics: diagnostics,
                    caller: caller,
                    standardOnnxOpsetVersion: standardOnnxOpsetVersion);
                continue;
            }

            if (TryGetInvocationName(invocation.Target, out var nestedBlockName)
                && blocks.ContainsKey(nestedBlockName))
            {
                var nestedArguments = invocation.Arguments
                    .Select(argument => ResolveExpression(argument, bindings))
                    .ToArray();
                EmitModuleCall(
                    graph: graph,
                    moduleCall: CompilerModuleCall.CreateWithArguments(
                        name: $"{moduleCall.Name}__{nestedBlockName}{index}",
                        targetBlock: nestedBlockName,
                        arguments: nestedArguments,
                        outputs: [output],
                        span: invocation.Span),
                    blocks: blocks,
                    diagnostics: diagnostics,
                    caller: nestedBlockName,
                    standardOnnxOpsetVersion: standardOnnxOpsetVersion,
                    callStack: nestedCallStack);
                continue;
            }

            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Block '{block.Name}' calls an operation without a registered ONNX mapping.");
        }
    }

    private static void EmitMappedInvocation(
        OnnxGraph graph,
        string name,
        CompilerValueReference output,
        CompilerInvocationExpression invocation,
        CompilerOperator mapping,
        CompilerExpression? receiver,
        IReadOnlyDictionary<string, CompilerExpression> bindings,
        List<CompilerDiagnostic> diagnostics,
        string? caller,
        long? standardOnnxOpsetVersion
    )
    {
        var expressions = new List<CompilerExpression>();
        if (receiver is not null)
        {
            expressions.Add(receiver);
        }

        var requiredInputs = mapping.InputCount - expressions.Count;
        if (requiredInputs < 0
            || invocation.Arguments.Count < requiredInputs + mapping.FixedTorchSharpArguments.Count
            || invocation.Arguments.Count > requiredInputs + mapping.AttributeNames.Count + mapping.FixedTorchSharpArguments.Count)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Call to '{mapping.TorchSharpNames[0]}' has an unsupported input or attribute configuration.");
        }

        expressions.AddRange(invocation.Arguments.Take(requiredInputs));
        var inputs = expressions.Select(expression => ResolveReference(expression, bindings)).ToArray();
        var attributes = new List<CompilerAttribute>();
        foreach (var (argument, index) in invocation.Arguments
            .Skip(requiredInputs)
            .Take(mapping.AttributeNames.Count)
            .Select((argument, index) => (argument, index)))
        {
            var resolvedArgument = ResolveExpression(argument, bindings);
            if (resolvedArgument is not CompilerLiteralExpression literal)
            {
                throw new CompilerConversionException(
                    CompilerDiagnosticCodes.Unsupported,
                    $"Call to '{mapping.TorchSharpNames[0]}' requires literal arguments for mapped attributes.");
            }

            attributes.Add(new CompilerAttribute(mapping.AttributeNames[index], literal.Literal));
        }

        foreach (var (argument, index) in invocation.Arguments
            .Skip(invocation.Arguments.Count - mapping.FixedTorchSharpArguments.Count)
            .Select((argument, index) => (argument, index)))
        {
            if (ResolveExpression(argument, bindings) is not CompilerLiteralExpression
                {
                    Literal: CompilerFloatingPointLiteral fixedValue,
                }
                || (float)fixedValue.Value != mapping.FixedTorchSharpArguments[index])
            {
                throw new CompilerConversionException(
                    CompilerDiagnosticCodes.Unsupported,
                    $"Call to '{mapping.TorchSharpNames[0]}' has unsupported fixed trailing arguments.");
            }
        }

        var operation = mapping.CreateNode(
            name: name,
            inputs: inputs,
            outputs: [output],
            attributes: attributes,
            span: invocation.Span);
        if (!mapping.Accepts(operation))
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Call to '{mapping.TorchSharpNames[0]}' has an unsupported ONNX signature.");
        }

        EmitOnnxNode(graph, operation, diagnostics, caller, standardOnnxOpsetVersion);
    }

    private static IReadOnlyList<CompilerExpression> FindReturns(
        CompilerStatement statement,
        IReadOnlyDictionary<string, CompilerExpression> bindings
    )
    {
        var results = new List<CompilerExpression>();
        CollectReturns(statement, results, bindings);
        return results;
    }

    private static void CollectReturns(
        CompilerStatement statement,
        List<CompilerExpression> results,
        IReadOnlyDictionary<string, CompilerExpression> bindings
    )
    {
        switch (statement)
        {
            case CompilerReturnStatement { Expression: not null } returnStatement:
                if (returnStatement.Expression is CompilerTupleExpression tuple)
                {
                    results.AddRange(tuple.Items);
                }
                else
                {
                    results.Add(returnStatement.Expression);
                }

                break;
            case CompilerBlockStatement block:
                foreach (var child in block.Statements)
                {
                    CollectReturns(child, results, bindings);
                }

                break;
            case CompilerStaticIfStatement conditional:
                if (TryEvaluateStaticBoolean(ResolveExpression(conditional.Condition, bindings), out var condition))
                {
                    CollectReturns(
                        condition ? conditional.WhenTrue : conditional.WhenFalse ?? new CompilerBlockStatement([]),
                        results,
                        bindings);
                }

                break;
            default:
                throw new CompilerConversionException(
                    CompilerDiagnosticCodes.Unsupported,
                    $"Statement '{statement.GetType().Name}' in an inlined block cannot be lowered to ONNX.");
        }
    }

    private static bool TryEvaluateStaticBoolean(CompilerExpression expression, out bool value)
    {
        if (expression is CompilerLiteralExpression { Literal: CompilerBooleanLiteral literal })
        {
            value = literal.Value;
            return true;
        }

        if (expression is CompilerUnaryExpression { Operator: "!", Expression: var operand }
            && TryEvaluateStaticBoolean(operand, out var operandValue))
        {
            value = !operandValue;
            return true;
        }

        value = false;
        return false;
    }

    private static CompilerValueReference ResolveReference(
        CompilerExpression expression,
        IReadOnlyDictionary<string, CompilerExpression> bindings
    )
    {
        if (ResolveExpression(expression, bindings) is not CompilerReferenceExpression reference)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                "Only helper arguments that reference input values can be lowered to ONNX.");
        }

        return new CompilerValueReference(reference.Name);
    }

    private static CompilerExpression ResolveExpression(
        CompilerExpression expression,
        IReadOnlyDictionary<string, CompilerExpression> bindings
    )
    {
        if (expression is CompilerReferenceExpression reference
            && bindings.TryGetValue(reference.Name, out var boundExpression))
        {
            if (boundExpression is CompilerReferenceExpression boundReference
                && string.Equals(boundReference.Name, reference.Name, StringComparison.Ordinal))
            {
                return expression;
            }

            return ResolveExpression(boundExpression, bindings);
        }

        return expression;
    }

    private static bool TryGetInvocationName(CompilerExpression expression, out string name)
    {
        if (expression is CompilerReferenceExpression reference)
        {
            name = reference.Name;
            return true;
        }

        name = string.Empty;
        return false;
    }

    private static void AddInitializer(
        OnnxGraph graph,
        CompilerStateMember initializer,
        List<CompilerDiagnostic> diagnostics,
        string? caller
    )
    {
        switch (initializer.Value)
        {
            case CompilerTensorLiteral tensor:
                AddTensor(graph, initializer.Name, tensor);
                break;
            case CompilerScalarLiteral scalar:
                AddTensor(
                    graph,
                    initializer.Name,
                    new CompilerTensorLiteral(scalar.ElementType, Array.Empty<CompilerDimension>(), [scalar]));
                break;
            case CompilerSparseTensorLiteral sparse:
                AddSparseTensor(graph, initializer.Name, sparse);
                break;
            default:
                throw new CompilerConversionException(
                    CompilerDiagnosticCodes.Unsupported,
                    $"Initializer '{initializer.Name}' is not a tensor or sparse tensor payload.");
        }
    }

    private static OnnxValue CreateOnnxValue(string name, OnnxValueType type)
    {
        var valueType = typeof(OnnxValue<>).MakeGenericType(type.GetType());
        var instance = Activator.CreateInstance(valueType, name, type);
        if (instance is not OnnxValue onnxValue)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"An ONNX value of runtime type '{valueType.FullName}' could not be created.");
        }

        return onnxValue;
    }

    private static void EmitOnnxNode(
        OnnxGraph graph,
        CompilerOnnxStep operation,
        List<CompilerDiagnostic> diagnostics,
        string? caller,
        long? standardOnnxOpsetVersion
    )
    {
        if (operation.Node.GetType() == typeof(OnnxNode)
            && operation.Descriptor.Capability != CompilerOperationCapability.Unsupported
            && (operation.Node.Domain is "" or "ai.onnx"))
        {
            graph.AddNode(operation.Node);
            return;
        }

        var hasMapping = CompilerOperatorRegistry.TryGetOnnx(operation.Node, out var compilerOperator);
        if (operation.Descriptor.Capability == CompilerOperationCapability.Unsupported)
        {
            diagnostics.Add(new CompilerDiagnostic(
                code: CompilerDiagnosticCodes.Unsupported,
                message: $"Operation '{operation.Name}' is emitted through generic ONNX passthrough because no semantic mapping is registered.",
                stage: CompilerDiagnosticStage.Emit,
                severity: CompilerDiagnosticSeverity.Warning,
                span: operation.Span,
                context: new CompilerDiagnosticContext(
                    caller: caller,
                    callee: operation.Descriptor.Name)));
        }
        else if (!hasMapping || compilerOperator is null)
        {
            diagnostics.Add(new CompilerDiagnostic(
                code: CompilerDiagnosticCodes.Unsupported,
                message: $"Operation '{operation.Name}' declares a semantic capability without a registered compiler mapping.",
                stage: CompilerDiagnosticStage.Emit,
                severity: CompilerDiagnosticSeverity.Error,
                span: operation.Span,
                context: new CompilerDiagnosticContext(caller, operation.Descriptor.Name)));
            return;
        }

        if (hasMapping && compilerOperator is not null)
        {
            compilerOperator.PrintOnnx(graph, operation, standardOnnxOpsetVersion);
            return;
        }

        graph.AddNode(operation.Node);
    }

    internal static OnnxAttribute CreateOnnxAttribute(
        CompilerAttribute attribute,
        List<CompilerDiagnostic> diagnostics,
        string? caller
    )
    {
        var value = ToOnnxAttributeValue(attribute.Value, diagnostics, caller);
        var valueType = value.GetType();
        var attributeType = typeof(OnnxAttribute<>).MakeGenericType(valueType);
        var instance = Activator.CreateInstance(
            attributeType,
            attribute.Name,
            value);
        if (instance is not OnnxAttribute onnxAttribute)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"ONNX attribute '{attribute.Name}' could not be created.");
        }

        return onnxAttribute;
    }

    private static object ToOnnxAttributeValue(
        CompilerLiteral literal,
        List<CompilerDiagnostic> diagnostics,
        string? caller
    )
    {
        switch (literal)
        {
            case CompilerGraphLiteral graphLiteral:
                var nestedModelResult = EmitModel(graphLiteral.Graph);
                if (!nestedModelResult.IsSuccess)
                {
                    throw new CompilerConversionException(
                        CompilerDiagnosticCodes.Unsupported,
                        $"Nested graph '{graphLiteral.Graph.Name}' could not be emitted.");
                }

                diagnostics.AddRange(nestedModelResult.Diagnostics);
                if (nestedModelResult.Value is not { } nestedModel)
                {
                    throw new CompilerConversionException(
                        CompilerDiagnosticCodes.InvalidSource,
                        $"Nested graph '{graphLiteral.Graph.Name}' emitted no ONNX model.");
                }

                return nestedModel.Graph;
            case CompilerTensorLiteral tensorLiteral:
                return CreateTensor(tensorLiteral);
            case CompilerSparseTensorLiteral sparseLiteral:
                return CreateSparseTensor(sparseLiteral);
            case CompilerTypeLiteral typeLiteral:
                return OnnxCompilerTypeMap.ToOnnxType(typeLiteral.Value);
            case CompilerArrayLiteral arrayLiteral:
                return CreateArrayLiteral(arrayLiteral, diagnostics, caller);
            case CompilerTupleLiteral:
                throw new CompilerConversionException(
                    CompilerDiagnosticCodes.Unsupported,
                    "Tuple literals do not have an ONNX attribute representation.");
            case CompilerScalarLiteral scalarLiteral:
                return CompilerElementTypeMap.ToOnnxValue(scalarLiteral);
            default:
                throw new CompilerConversionException(
                    CompilerDiagnosticCodes.Unsupported,
                    $"Literal type '{literal.GetType().Name}' cannot be emitted as an ONNX attribute.");
        }
    }

    private static object CreateArrayLiteral(
        CompilerArrayLiteral literal,
        List<CompilerDiagnostic> diagnostics,
        string? caller
    )
    {
        if (literal.Items.Count == 0)
        {
            return CreateEmptyArray(literal.ItemType);
        }

        var items = literal.Items
            .Select(x => ToOnnxAttributeValue(x, diagnostics, caller))
            .ToArray();
        var itemType = items[0].GetType();
        if (items.Any(x => x.GetType() != itemType))
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Ambiguous,
                "An ONNX attribute array contains values with different runtime types.");
        }

        var array = Array.CreateInstance(itemType, items.Length);
        for (var index = 0; index < items.Length; index++)
        {
            array.SetValue(items[index], index);
        }

        return array;
    }

    private static Array CreateEmptyArray(string? itemType)
    {
        var elementType = itemType switch
        {
            "System.Single" => typeof(float),
            "System.Int64" => typeof(long),
            "System.String" => typeof(string),
            "Onnxify.OnnxTensor" => typeof(OnnxTensor),
            "Onnxify.OnnxGraph" => typeof(OnnxGraph),
            "Onnxify.OnnxSparseTensor" => typeof(OnnxSparseTensor),
            "Onnxify.OnnxValueType" => typeof(OnnxValueType),
            _ => throw new CompilerConversionException(
                CompilerDiagnosticCodes.Ambiguous,
                $"An empty ONNX attribute array has unsupported element type '{itemType}'."),
        };

        return Array.CreateInstance(elementType, 0);
    }

    private static void AddTensor(
        OnnxGraph graph,
        string name,
        CompilerTensorLiteral tensor
    )
    {
        var array = CompilerElementTypeMap.ToArray(tensor);
        var method = typeof(OnnxGraph)
            .GetMethods(BindingFlags.Public | BindingFlags.Instance)
            .Single(x => x.Name == nameof(OnnxGraph.AddTensor) && x.IsGenericMethodDefinition);
        var elementType = array.GetType().GetElementType();
        if (elementType is null)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Tensor initializer '{name}' has no runtime element type.");
        }

        method.MakeGenericMethod(elementType)
            .Invoke(graph, [name, tensor.Dimensions.Select(ToFixedDimension).ToArray(), array]);
    }

    private static void AddSparseTensor(
        OnnxGraph graph,
        string name,
        CompilerSparseTensorLiteral sparse
    )
    {
        var values = CompilerElementTypeMap.ToArray(sparse.Values);
        var indices = CompilerElementTypeMap.ToArray(sparse.Indices);
        var method = typeof(OnnxGraph)
            .GetMethods(BindingFlags.Public | BindingFlags.Instance)
            .Single(x => x.Name == nameof(OnnxGraph.AddSparseTensor) && x.IsGenericMethodDefinition);
        var valueElementType = values.GetType().GetElementType();
        var indexElementType = indices.GetType().GetElementType();
        if (valueElementType is null || indexElementType is null)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Sparse initializer '{name}' has no runtime element type.");
        }

        method.MakeGenericMethod(
                valueElementType,
                indexElementType)
            .Invoke(
                graph,
                [
                    name,
                    sparse.Dimensions.Select(ToFixedDimension).ToArray(),
                    sparse.Values.Dimensions.Select(ToFixedDimension).ToArray(),
                    values,
                    sparse.Indices.Dimensions.Select(ToFixedDimension).ToArray(),
                    indices,
                ]);
    }

    private static OnnxSparseTensor CreateSparseTensor(CompilerSparseTensorLiteral sparse)
    {
        var model = OnnxModel.Create();
        AddSparseTensor(model.Graph, "attribute", sparse);
        var result = model.Graph.SparseInitializers.Single();
        return result;
    }

    private static OnnxTensor CreateTensor(CompilerTensorLiteral tensor)
    {
        var model = OnnxModel.Create();
        AddTensor(model.Graph, "attribute", tensor);
        var result = model.Graph.Initializers.Single();
        return result;
    }

    private static long ToFixedDimension(CompilerDimension dimension)
    {
        return dimension is CompilerFixedDimension fixedDimension
            ? fixedDimension.Value
            : throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                "ONNX tensor payload dimensions must be fixed.");
    }
}

internal static class OnnxCompilerTypeMap
{
    public static CompilerType FromOnnxType(OnnxValueType type)
    {
        return type switch
        {
            OnnxTensorType tensor => new CompilerTensorType(
                CompilerElementTypeMap.FromSystemType(tensor.Type),
                tensor.Shape?.Dimensions.Select(ToCompilerDimension),
                tensor.Denotation),
            OnnxSparseTensorType sparse => new CompilerSparseTensorType(
                CompilerElementTypeMap.FromSystemType(sparse.Type),
                sparse.Shape?.Dimensions.Select(ToCompilerDimension),
                sparse.Denotation),
            OnnxSequenceType sequence => new CompilerSequenceType(
                FromOnnxType(sequence.ElementType),
                sequence.Denotation),
            OnnxOptionalType optional => new CompilerOptionalType(
                FromOnnxType(optional.ElementType),
                optional.Denotation),
            OnnxMapType map => new CompilerMapType(
                CompilerElementTypeMap.FromSystemType(map.KeyType),
                FromOnnxType(map.ValueType),
                map.Denotation),
            OnnxOpaqueType opaque => new CompilerOpaqueType(
                opaque.Domain,
                opaque.Name,
                opaque.Denotation),
            _ => throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"ONNX value type '{type.GetType().Name}' is not supported by the compiler intermediate representation."),
        };
    }

    public static OnnxValueType ToOnnxType(CompilerType type)
    {
        return type switch
        {
            CompilerTensorType tensor => new OnnxTensorType(
                CompilerElementTypeMap.ToSystemType(tensor.ElementType),
                tensor.Dimensions is null
                    ? null
                    : OnnxTensorShape.Create(tensor.Dimensions.Select(ToOnnxDimension)),
                tensor.Denotation),
            CompilerSparseTensorType sparse => new OnnxSparseTensorType(
                CompilerElementTypeMap.ToSystemType(sparse.ElementType),
                sparse.Dimensions is null
                    ? null
                    : OnnxTensorShape.Create(sparse.Dimensions.Select(ToOnnxDimension)),
                sparse.Denotation),
            CompilerSequenceType sequence => new OnnxSequenceType(
                ToOnnxType(sequence.ElementType),
                sequence.Denotation),
            CompilerOptionalType optional => new OnnxOptionalType(
                ToOnnxType(optional.ElementType),
                optional.Denotation),
            CompilerMapType map => new OnnxMapType(
                CompilerElementTypeMap.ToSystemType(map.KeyType),
                ToOnnxType(map.ValueType),
                map.Denotation),
            CompilerOpaqueType opaque => new OnnxOpaqueType(
                opaque.Domain,
                opaque.Name,
                opaque.Denotation),
            CompilerScalarType => throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                "ONNX value-info does not support scalar values without a tensor container."),
            CompilerTupleType => throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                "ONNX value-info does not support tuple values."),
            _ => throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Compiler type '{type.GetType().Name}' cannot be emitted to ONNX."),
        };
    }

    private static CompilerDimension ToCompilerDimension(OnnxDimension dimension)
    {
        return dimension.GetValue() switch
        {
            long value => new CompilerFixedDimension(value, dimension.Denotation),
            string value => new CompilerSymbolicDimension(value, dimension.Denotation),
            _ => new CompilerUnknownDimension(dimension.Denotation),
        };
    }

    private static OnnxDimension ToOnnxDimension(CompilerDimension dimension)
    {
        return dimension switch
        {
            CompilerFixedDimension fixedDimension => new OnnxDimension<long>(
                fixedDimension.Value,
                fixedDimension.Denotation),
            CompilerSymbolicDimension symbolicDimension => new OnnxDimension<string>(
                symbolicDimension.Name,
                symbolicDimension.Denotation),
            CompilerUnknownDimension unknownDimension => new OnnxDimensionNone(unknownDimension.Denotation),
            _ => throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Dimension '{dimension.GetType().Name}' cannot be emitted to ONNX."),
        };
    }
}

internal static class CompilerElementTypeMap
{
    public static CompilerElementType FromSystemType(Type type)
    {
        try
        {
            return FromOnnxType(OnnxElementTypeMap.GetDataType(type));
        }
        catch (NotImplementedException)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"CLR tensor element type '{type.FullName}' is not supported by the compiler intermediate representation.");
        }
    }

    public static Type ToSystemType(CompilerElementType elementType)
    {
        try
        {
            return OnnxElementTypeMap.GetSystemType(ToOnnxType(elementType));
        }
        catch (NotImplementedException)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Compiler element type '{elementType}' is not supported by Onnxify.");
        }
    }

    private static CompilerElementType FromOnnxType(Onnx.TensorProto.Types.DataType dataType) => dataType switch
    {
        Onnx.TensorProto.Types.DataType.Undefined => CompilerElementType.Unknown,
        Onnx.TensorProto.Types.DataType.Bool => CompilerElementType.Boolean,
        Onnx.TensorProto.Types.DataType.Int8 => CompilerElementType.Int8,
        Onnx.TensorProto.Types.DataType.Uint8 => CompilerElementType.UInt8,
        Onnx.TensorProto.Types.DataType.Int16 => CompilerElementType.Int16,
        Onnx.TensorProto.Types.DataType.Uint16 => CompilerElementType.UInt16,
        Onnx.TensorProto.Types.DataType.Int32 => CompilerElementType.Int32,
        Onnx.TensorProto.Types.DataType.Uint32 => CompilerElementType.UInt32,
        Onnx.TensorProto.Types.DataType.Int64 => CompilerElementType.Int64,
        Onnx.TensorProto.Types.DataType.Uint64 => CompilerElementType.UInt64,
        Onnx.TensorProto.Types.DataType.Float16 => CompilerElementType.Float16,
        Onnx.TensorProto.Types.DataType.Bfloat16 => CompilerElementType.BFloat16,
        Onnx.TensorProto.Types.DataType.Float => CompilerElementType.Float32,
        Onnx.TensorProto.Types.DataType.Double => CompilerElementType.Float64,
        Onnx.TensorProto.Types.DataType.String => CompilerElementType.String,
        Onnx.TensorProto.Types.DataType.Complex64 => CompilerElementType.Complex64,
        Onnx.TensorProto.Types.DataType.Complex128 => CompilerElementType.Complex128,
        Onnx.TensorProto.Types.DataType.Float8E4M3Fn => CompilerElementType.Float8E4M3FN,
        Onnx.TensorProto.Types.DataType.Float8E4M3Fnuz => CompilerElementType.Float8E4M3FNUZ,
        Onnx.TensorProto.Types.DataType.Float8E5M2 => CompilerElementType.Float8E5M2,
        Onnx.TensorProto.Types.DataType.Float8E5M2Fnuz => CompilerElementType.Float8E5M2FNUZ,
        Onnx.TensorProto.Types.DataType.Float4E2M1 => CompilerElementType.Float4E2M1,
        Onnx.TensorProto.Types.DataType.Float8E8M0 => CompilerElementType.Float8E8M0,
        Onnx.TensorProto.Types.DataType.Uint4 => CompilerElementType.UInt4,
        Onnx.TensorProto.Types.DataType.Int4 => CompilerElementType.Int4,
        Onnx.TensorProto.Types.DataType.Uint2 => CompilerElementType.UInt2,
        Onnx.TensorProto.Types.DataType.Int2 => CompilerElementType.Int2,
        _ => throw new NotImplementedException($"ONNX element type '{dataType}' is not mapped by the compiler."),
    };

    private static Onnx.TensorProto.Types.DataType ToOnnxType(CompilerElementType elementType) => elementType switch
    {
        CompilerElementType.Unknown => Onnx.TensorProto.Types.DataType.Undefined,
        CompilerElementType.Boolean => Onnx.TensorProto.Types.DataType.Bool,
        CompilerElementType.Int8 => Onnx.TensorProto.Types.DataType.Int8,
        CompilerElementType.UInt8 => Onnx.TensorProto.Types.DataType.Uint8,
        CompilerElementType.Int16 => Onnx.TensorProto.Types.DataType.Int16,
        CompilerElementType.UInt16 => Onnx.TensorProto.Types.DataType.Uint16,
        CompilerElementType.Int32 => Onnx.TensorProto.Types.DataType.Int32,
        CompilerElementType.UInt32 => Onnx.TensorProto.Types.DataType.Uint32,
        CompilerElementType.Int64 => Onnx.TensorProto.Types.DataType.Int64,
        CompilerElementType.UInt64 => Onnx.TensorProto.Types.DataType.Uint64,
        CompilerElementType.Float16 => Onnx.TensorProto.Types.DataType.Float16,
        CompilerElementType.BFloat16 => Onnx.TensorProto.Types.DataType.Bfloat16,
        CompilerElementType.Float32 => Onnx.TensorProto.Types.DataType.Float,
        CompilerElementType.Float64 => Onnx.TensorProto.Types.DataType.Double,
        CompilerElementType.String => Onnx.TensorProto.Types.DataType.String,
        CompilerElementType.Complex64 => Onnx.TensorProto.Types.DataType.Complex64,
        CompilerElementType.Complex128 => Onnx.TensorProto.Types.DataType.Complex128,
        CompilerElementType.Float8E4M3FN => Onnx.TensorProto.Types.DataType.Float8E4M3Fn,
        CompilerElementType.Float8E4M3FNUZ => Onnx.TensorProto.Types.DataType.Float8E4M3Fnuz,
        CompilerElementType.Float8E5M2 => Onnx.TensorProto.Types.DataType.Float8E5M2,
        CompilerElementType.Float8E5M2FNUZ => Onnx.TensorProto.Types.DataType.Float8E5M2Fnuz,
        CompilerElementType.Float4E2M1 => Onnx.TensorProto.Types.DataType.Float4E2M1,
        CompilerElementType.Float8E8M0 => Onnx.TensorProto.Types.DataType.Float8E8M0,
        CompilerElementType.UInt4 => Onnx.TensorProto.Types.DataType.Uint4,
        CompilerElementType.Int4 => Onnx.TensorProto.Types.DataType.Int4,
        CompilerElementType.UInt2 => Onnx.TensorProto.Types.DataType.Uint2,
        CompilerElementType.Int2 => Onnx.TensorProto.Types.DataType.Int2,
        _ => throw new NotImplementedException($"Compiler element type '{elementType}' has no ONNX mapping."),
    };

    public static string ToCSharpTypeName(CompilerElementType elementType)
    {
        var fullName = ToSystemType(elementType).FullName;
        if (string.IsNullOrWhiteSpace(fullName))
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Compiler element type '{elementType}' has no fully qualified CLR type name.");
        }

        return "global::" + fullName.Replace('+', '.');
    }

    public static string ToCSharpTypeNameOrObject(CompilerElementType elementType)
    {
        try
        {
            return ToCSharpTypeName(elementType);
        }
        catch (CompilerConversionException)
        {
            return "object";
        }
    }

    public static string ToTorchSharpScalarTypeName(CompilerElementType elementType) => elementType switch
    {
        CompilerElementType.Boolean => "Bool",
        CompilerElementType.Int8 => "Int8",
        CompilerElementType.UInt8 => "Byte",
        CompilerElementType.Int16 => "Int16",
        CompilerElementType.UInt16 => "UInt16",
        CompilerElementType.Int32 => "Int32",
        CompilerElementType.UInt32 => "UInt32",
        CompilerElementType.Int64 => "Int64",
        CompilerElementType.UInt64 => "UInt64",
        CompilerElementType.Float16 => "Float16",
        CompilerElementType.BFloat16 => "BFloat16",
        CompilerElementType.Float32 => "Float32",
        CompilerElementType.Float64 => "Float64",
        _ => throw new CompilerConversionException(
            CompilerDiagnosticCodes.Unsupported,
            $"Compiler element type '{elementType}' has no supported TorchSharp scalar type."),
    };

    public static CompilerLiteral ToLiteral(object value)
    {
        return value switch
        {
            bool boolean => new CompilerBooleanLiteral(boolean),
            sbyte signedByte => new CompilerSignedIntegerLiteral(CompilerElementType.Int8, signedByte),
            byte unsignedByte => new CompilerUnsignedIntegerLiteral(CompilerElementType.UInt8, unsignedByte),
            short signedShort => new CompilerSignedIntegerLiteral(CompilerElementType.Int16, signedShort),
            ushort unsignedShort => new CompilerUnsignedIntegerLiteral(CompilerElementType.UInt16, unsignedShort),
            int signedInt => new CompilerSignedIntegerLiteral(CompilerElementType.Int32, signedInt),
            uint unsignedInt => new CompilerUnsignedIntegerLiteral(CompilerElementType.UInt32, unsignedInt),
            long signedLong => new CompilerSignedIntegerLiteral(CompilerElementType.Int64, signedLong),
            ulong unsignedLong => new CompilerUnsignedIntegerLiteral(CompilerElementType.UInt64, unsignedLong),
            float single => new CompilerFloatingPointLiteral(CompilerElementType.Float32, single),
            double doubleValue => new CompilerFloatingPointLiteral(CompilerElementType.Float64, doubleValue),
            string text => new CompilerStringLiteral(text),
            _ => throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Attribute scalar type '{value.GetType().FullName}' is not supported."),
        };
    }

    public static CompilerScalarLiteral ToScalarLiteral(
        CompilerElementType elementType,
        object value
    )
    {
        if (elementType is CompilerElementType.Complex64 or CompilerElementType.Complex128)
        {
            var real = Convert.ToDouble(GetRequiredNumericProperty(value, "Real"));
            var imaginary = Convert.ToDouble(GetRequiredNumericProperty(value, "Imaginary"));
            return new CompilerComplexLiteral(elementType, real, imaginary);
        }

        if (elementType is CompilerElementType.BFloat16)
        {
            return new CompilerPackedScalarLiteral(
                elementType,
                BFloat16Helper.ToEncoded((BFloat16)value));
        }

        if (elementType is CompilerElementType.Float8E4M3FN
            or CompilerElementType.Float8E4M3FNUZ
            or CompilerElementType.Float8E5M2
            or CompilerElementType.Float8E5M2FNUZ
            or CompilerElementType.Float4E2M1
            or CompilerElementType.Float8E8M0
            or CompilerElementType.UInt4
            or CompilerElementType.Int4
            or CompilerElementType.UInt2
            or CompilerElementType.Int2)
        {
            var raw = GetRequiredNumericProperty(value, "Value");
            return new CompilerPackedScalarLiteral(elementType, Convert.ToUInt64(raw));
        }

        return elementType switch
        {
            CompilerElementType.Boolean => new CompilerBooleanLiteral(Convert.ToBoolean(value)),
            CompilerElementType.Int8 or CompilerElementType.Int16 or CompilerElementType.Int32 or CompilerElementType.Int64
                => new CompilerSignedIntegerLiteral(elementType, Convert.ToInt64(value)),
            CompilerElementType.UInt8 or CompilerElementType.UInt16 or CompilerElementType.UInt32 or CompilerElementType.UInt64
                => new CompilerUnsignedIntegerLiteral(elementType, Convert.ToUInt64(value)),
            CompilerElementType.Float16 or CompilerElementType.Float32 or CompilerElementType.Float64
                => new CompilerFloatingPointLiteral(elementType, ToDouble(value)),
            CompilerElementType.String => new CompilerStringLiteral(Convert.ToString(value) ?? string.Empty),
            _ => throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Tensor element type '{elementType}' is not supported."),
        };
    }

    public static object ToOnnxValue(CompilerScalarLiteral literal)
    {
        return literal switch
        {
            CompilerBooleanLiteral boolean => boolean.Value,
            CompilerSignedIntegerLiteral signed => ConvertToRequiredValue(
                signed.Value,
                ToSystemType(signed.ElementType),
                signed.ElementType),
            CompilerUnsignedIntegerLiteral unsigned => ConvertToRequiredValue(
                unsigned.Value,
                ToSystemType(unsigned.ElementType),
                unsigned.ElementType),
            CompilerFloatingPointLiteral floating => ConvertFloating(floating),
            CompilerComplexLiteral complex => CreateComplex(complex),
            CompilerStringLiteral text => text.Value,
            CompilerPackedScalarLiteral packed => CreatePacked(packed),
            _ => throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Scalar literal '{literal.GetType().Name}' cannot be emitted to ONNX."),
        };
    }

    public static Array ToArray(CompilerTensorLiteral tensor)
    {
        var type = ToSystemType(tensor.ElementType);
        var array = Array.CreateInstance(type, tensor.Values.Count);
        for (var index = 0; index < tensor.Values.Count; index++)
        {
            array.SetValue(ToOnnxValue(tensor.Values[index]), index);
        }

        return array;
    }

    private static object ConvertFloating(CompilerFloatingPointLiteral literal)
    {
        return literal.ElementType switch
        {
            CompilerElementType.Float16 => ConvertToRequiredValue(
                literal.Value,
                ToSystemType(literal.ElementType),
                literal.ElementType),
            CompilerElementType.Float32 => (float)literal.Value,
            CompilerElementType.Float64 => literal.Value,
            _ => throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Floating literal element type '{literal.ElementType}' is not supported."),
        };
    }

    private static object CreateComplex(CompilerComplexLiteral literal)
    {
        var type = ToSystemType(literal.ElementType);
        var complex = Activator.CreateInstance(
            type,
            literal.ElementType == CompilerElementType.Complex64
                ? (object)(float)literal.Real
                : literal.Real,
            literal.ElementType == CompilerElementType.Complex64
                ? (object)(float)literal.Imaginary
                : literal.Imaginary);
        if (complex is null)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Complex scalar type '{literal.ElementType}' could not be constructed.");
        }

        return complex;
    }

    private static object CreatePacked(CompilerPackedScalarLiteral literal)
    {
        if (literal.ElementType is CompilerElementType.BFloat16)
        {
            return BFloat16Helper.FromEncoded(checked((ushort)literal.EncodedValue));
        }

        var type = ToSystemType(literal.ElementType);
        var encodedFactory = type.GetMethod(
            "FromEncoded",
            BindingFlags.Public | BindingFlags.Static);
        if (encodedFactory is not null)
        {
            var encodedType = encodedFactory.GetParameters().Single().ParameterType;
            var encoded = Convert.ChangeType(literal.EncodedValue, encodedType);
            var packed = encodedFactory.Invoke(null, [encoded]);
            if (packed is null)
            {
                throw new CompilerConversionException(
                    CompilerDiagnosticCodes.Unsupported,
                    $"Packed scalar type '{literal.ElementType}' returned no value from FromEncoded.");
            }

            return packed;
        }

        var constructorArgument = literal.ElementType switch
        {
            CompilerElementType.Int4 or CompilerElementType.Int2 => (object)(sbyte)literal.EncodedValue,
            _ => (object)(byte)literal.EncodedValue,
        };

        var constructor = type.GetConstructor([constructorArgument.GetType()]);
        if (constructor is null)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Lossy,
                $"The encoded payload for '{literal.ElementType}' cannot be reconstructed by the current Onnxify numeric wrapper.");
        }

        return constructor.Invoke([constructorArgument]);
    }

    private static object GetRequiredNumericProperty(object value, string propertyName)
    {
        var property = value.GetType().GetProperty(propertyName);
        if (property?.GetValue(value) is not { } propertyValue)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.InvalidSource,
                $"Numeric value '{value.GetType().FullName}' does not expose a usable '{propertyName}' property.");
        }

        return propertyValue;
    }

    private static object ConvertToRequiredValue(
        object value,
        Type targetType,
        CompilerElementType elementType
    )
    {
        object? converted;
        if (targetType == typeof(Float16))
        {
            converted = OnnxNumericConversions.Float16FromSingle((float)ToDouble(value));
        }
        else
        {
            converted = Convert.ChangeType(value, targetType);
        }
        if (converted is null)
        {
            throw new CompilerConversionException(
                CompilerDiagnosticCodes.Unsupported,
                $"Scalar value of element type '{elementType}' could not be converted to '{targetType.FullName}'.");
        }

        return converted;
    }

    private static double ToDouble(object value)
    {
        return value switch
        {
            Float16 half => OnnxNumericConversions.Float16ToSingle(half),
            _ => Convert.ToDouble(value),
        };
    }
}
