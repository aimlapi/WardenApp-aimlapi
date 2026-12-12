import XCTest
@testable import Warden

private final class AimlapiStubURLProtocol: URLProtocol {
    static var responseBody = Data()
    static var capturedRequests: [URLRequest] = []

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        Self.capturedRequests.append(request)
        let response = HTTPURLResponse(
            url: request.url!,
            statusCode: 200,
            httpVersion: "HTTP/1.1",
            headerFields: ["Content-Type": "application/json"]
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Self.responseBody)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

final class AimlapiProviderTests: XCTestCase {
    private let testKey = "test-key"

    override func tearDown() {
        AimlapiStubURLProtocol.capturedRequests = []
        AimlapiStubURLProtocol.responseBody = Data()
        super.tearDown()
    }

    private func presetURL() throws -> URL {
        let preset = try XCTUnwrap(AppConstants.defaultApiConfigurations["aimlapi"])
        return try XCTUnwrap(URL(string: preset.url))
    }

    private func makeStubSession() -> URLSession {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [AimlapiStubURLProtocol.self]
        return URLSession(configuration: configuration)
    }

    // MARK: - Preset

    func testPresetIsListedAsOpenAICompatibleProvider() throws {
        XCTAssertTrue(AppConstants.apiTypes.contains("aimlapi"))

        let preset = try XCTUnwrap(AppConstants.defaultApiConfigurations["aimlapi"])
        XCTAssertEqual(preset.name, "AI/ML API")
        XCTAssertEqual(preset.inherits, "chatgpt")
        XCTAssertTrue(preset.modelsFetching)
        XCTAssertTrue(preset.models.contains(preset.defaultModel))
        XCTAssertEqual(APIServiceManager.getDefaultModelForService("aimlapi"), preset.defaultModel)
    }

    func testPresetPointsAtExactAimlapiHostOverHTTPS() throws {
        let url = try presetURL()
        XCTAssertEqual(url.scheme, "https")
        XCTAssertEqual(url.host, "api.aimlapi.com")
        XCTAssertEqual(url.path, "/v1/chat/completions")
    }

    func testProviderIDNormalizesAimlapiNames() {
        XCTAssertEqual(ProviderID(normalizing: "aimlapi"), .aimlapi)
        XCTAssertEqual(ProviderID(normalizing: "AI/ML API"), .aimlapi)
        XCTAssertTrue(ProviderAttachmentCapabilities.forProvider(.aimlapi).supportsImageInputs)
    }

    func testFactoryUsesOpenAICompatibleHandler() throws {
        let config = APIServiceConfig(name: "aimlapi", apiUrl: try presetURL(), apiKey: testKey, model: "openai/gpt-4.1-mini")
        let service = APIServiceFactory.createAPIService(config: config)
        XCTAssertTrue(type(of: service) == ChatGPTHandler.self)
    }

    // MARK: - Requests

    func testChatRequestSendsBearerKeyToAimlapiHostOnly() async throws {
        let config = APIServiceConfig(name: "aimlapi", apiUrl: try presetURL(), apiKey: testKey, model: "openai/gpt-4.1-mini")
        let handler = ChatGPTHandler(config: config, session: .shared, streamingSession: .shared)

        let request = try await handler.prepareRequest(
            requestMessages: [["role": "user", "content": "hi"]],
            tools: nil,
            model: config.model,
            settings: GenerationSettings(temperature: 0.2, reasoningEffort: .off),
            attachmentPolicy: .preferProviderAttachments,
            stream: true
        )

        XCTAssertEqual(request.url?.host, "api.aimlapi.com")
        XCTAssertEqual(request.value(forHTTPHeaderField: "Authorization"), "Bearer \(testKey)")
        XCTAssertNil(request.value(forHTTPHeaderField: "X-AIMLAPI-Source"))
    }

    func testFetchModelsKeepsOnlyChatCompletionsEntries() async throws {
        let catalog: [String: Any] = [
            "data": [
                ["id": "openai/gpt-4.1-mini", "type": "openai/chat-completions"],
                ["id": "openai/gpt-4.1-mini", "type": "openai/responses/submit"],
                ["id": "anthropic/claude-sonnet-4.5", "type": "anthropic/messages"],
                ["id": "anthropic/claude-sonnet-4.5", "type": "openai/chat-completions"],
                ["id": "flux/schnell", "type": "openai/image-generations"],
                ["id": "text-embedding-3-small", "type": "openai/embeddings"],
            ]
        ]
        AimlapiStubURLProtocol.responseBody = try JSONSerialization.data(withJSONObject: catalog)
        let session = makeStubSession()

        let config = APIServiceConfig(name: "aimlapi", apiUrl: try presetURL(), apiKey: testKey, model: "openai/gpt-4.1-mini")
        let handler = ChatGPTHandler(config: config, session: session, streamingSession: session)
        let models = try await handler.fetchModels()

        XCTAssertEqual(models.map(\.id), ["openai/gpt-4.1-mini", "anthropic/claude-sonnet-4.5"])

        let modelsRequest = try XCTUnwrap(AimlapiStubURLProtocol.capturedRequests.last)
        XCTAssertEqual(modelsRequest.url?.absoluteString, "https://api.aimlapi.com/v1/models")
        XCTAssertEqual(modelsRequest.value(forHTTPHeaderField: "Authorization"), "Bearer \(testKey)")

        // Other OpenAI-compatible providers keep the full list.
        let openAIConfig = APIServiceConfig(
            name: "chatgpt",
            apiUrl: URL(string: "https://example.com/v1/chat/completions")!,
            apiKey: testKey,
            model: "gpt-4o-mini"
        )
        let openAIHandler = ChatGPTHandler(config: openAIConfig, session: session, streamingSession: session)
        let openAIModels = try await openAIHandler.fetchModels()
        XCTAssertEqual(openAIModels.count, 6)
        XCTAssertEqual(AimlapiStubURLProtocol.capturedRequests.last?.url?.host, "example.com")
    }
}
