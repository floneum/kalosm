#![allow(missing_docs)]

use rand::seq::SliceRandom;
use url::Url;

use super::{
    document::{Document, IntoDocuments},
    get_article, ExtractDocumentError,
};

/// A search query that can be used to search for documents on the web.
///
/// # Example
/// ```rust, no_run
/// // You must have the SERPER_API_KEY environment variable set to run this example.
/// use kalosm_language::prelude::*;
///
/// #[tokio::main]
/// async fn main() {
///     let query = "What is the best way to learn a language?";
///     let api_key = std::env::var("SERPER_API_KEY").unwrap();
///     let search_query = SearchQuery::new(query, &api_key, 5);
///     let documents = search_query.into_documents().await.unwrap();
///     let mut text = String::new();
///     for document in documents {
///         for word in document.body().split(' ').take(300) {
///             text.push_str(word);
///             text.push(' ');
///         }
///         text.push('\n');
///     }
///     println!("{}", text);
/// }
/// ```
pub struct SearchQuery<'a> {
    query: &'a str,
    api_key: &'a str,
    top: usize,
}

impl<'a> SearchQuery<'a> {
    /// Create a new search query.
    pub fn new(query: &'a str, api_key: &'a str, top_n: usize) -> Self {
        Self {
            query,
            api_key,
            top: top_n,
        }
    }
}

impl IntoDocuments for SearchQuery<'_> {
    type Error = ExtractDocumentError;

    async fn into_documents(self) -> Result<Vec<Document>, Self::Error> {
        let mut search_results = search(self.api_key, self.query).await?;

        let mut documents = vec![];
        search_results.organic.shuffle(&mut rand::thread_rng());

        for result in search_results.organic.into_iter().take(self.top) {
            if let Some(link) = &result.link {
                documents.push(get_article(Url::parse(link)?).await?);
            }
        }

        Ok(documents)
    }
}

#[derive(serde::Serialize, serde::Deserialize, Debug)]
pub struct SearchResult {
    pub knowledge_graph: Option<KnowledgeGraph>,
    #[serde(default)]
    pub organic: Vec<Organic>,
    #[serde(default)]
    pub people_also_ask: Vec<PeopleAlsoAsk>,
    #[serde(default)]
    pub related_searches: Vec<RelatedSearches>,
}

#[derive(serde::Serialize, serde::Deserialize, Debug)]
pub struct KnowledgeGraph {
    pub title: String,
    pub type_: String,
    pub website: String,
    pub image_url: String,
    pub description: String,
    pub description_source: String,
    pub description_link: String,
    #[serde(default)]
    pub attributes: Vec<Attributes>,
}

#[derive(serde::Serialize, serde::Deserialize, Debug)]
pub struct Attributes {
    pub key: String,
    pub value: String,
}

#[derive(serde::Serialize, serde::Deserialize, Debug)]
pub struct Organic {
    pub title: Option<String>,
    pub link: Option<String>,
    #[serde(default)]
    pub snippet: String,
    #[serde(default)]
    pub sitelinks: Vec<Sitelinks>,
    pub position: u32,
}

#[derive(serde::Serialize, serde::Deserialize, Debug)]
pub struct Sitelinks {
    pub title: String,
    pub link: String,
}

#[derive(serde::Serialize, serde::Deserialize, Debug)]
pub struct PeopleAlsoAsk {
    pub question: String,
    pub snippet: String,
    pub title: String,
    pub link: String,
}

#[derive(serde::Serialize, serde::Deserialize, Debug)]
pub struct RelatedSearches {
    pub query: String,
}

pub async fn search(api_key: &str, query: &str) -> Result<SearchResult, reqwest::Error> {
    let url = Url::parse("https://google.serper.dev/search").unwrap();
    let client = reqwest::Client::new();
    let res = client
        .post(url)
        .header("X-API-KEY", api_key)
        .json(&serde_json::json!({
            "q": query
        }))
        .send()
        .await
        .unwrap();
    res.json().await
}

/// A search query backed by the [Keenable Search API](https://docs.keenable.ai/api-reference/search).
///
/// This works like [`SearchQuery`], but takes a Keenable API key instead of a Serper key.
/// Results are kept in Keenable's ranking order (best match first).
///
/// # Example
/// ```rust, no_run
/// // You must have the KEENABLE_API_KEY environment variable set to run this example.
/// use kalosm_language::prelude::*;
///
/// #[tokio::main]
/// async fn main() {
///     let query = "What is the best way to learn a language?";
///     let api_key = std::env::var("KEENABLE_API_KEY").unwrap();
///     let search_query = KeenableSearchQuery::new(query, &api_key, 5);
///     let documents = search_query.into_documents().await.unwrap();
///     for document in documents {
///         println!("{}", document.title());
///     }
/// }
/// ```
pub struct KeenableSearchQuery<'a> {
    query: &'a str,
    api_key: &'a str,
    top: usize,
}

impl<'a> KeenableSearchQuery<'a> {
    /// Create a new Keenable search query.
    pub fn new(query: &'a str, api_key: &'a str, top_n: usize) -> Self {
        Self {
            query,
            api_key,
            top: top_n,
        }
    }
}

impl IntoDocuments for KeenableSearchQuery<'_> {
    type Error = ExtractDocumentError;

    async fn into_documents(self) -> Result<Vec<Document>, Self::Error> {
        // Asking for zero documents should not send a (billed) search request.
        if self.top == 0 {
            return Ok(Vec::new());
        }

        let search_results = keenable_search(self.api_key, self.query, self.top).await?;

        let mut documents = vec![];
        for result in search_results.results.into_iter().take(self.top) {
            documents.push(get_article(Url::parse(&result.url)?).await?);
        }

        Ok(documents)
    }
}

/// The response of a Keenable search request.
#[derive(serde::Serialize, serde::Deserialize, Debug)]
pub struct KeenableSearchResult {
    #[serde(default)]
    pub results: Vec<KeenableResult>,
}

/// A single Keenable search result.
#[derive(serde::Serialize, serde::Deserialize, Debug)]
pub struct KeenableResult {
    #[serde(default)]
    pub title: String,
    pub url: String,
    #[serde(default)]
    pub snippet: String,
}

fn keenable_request_body(query: &str, max_results: usize) -> serde_json::Value {
    // Keenable accepts 1 to 50 results per request.
    serde_json::json!({
        "query": query,
        "max_results": max_results.clamp(1, 50),
    })
}

/// Search the web with the Keenable Search API.
pub async fn keenable_search(
    api_key: &str,
    query: &str,
    max_results: usize,
) -> Result<KeenableSearchResult, reqwest::Error> {
    let url = Url::parse("https://api.keenable.ai/v1/search").unwrap();
    let client = reqwest::Client::new();
    client
        .post(url)
        .header("X-API-Key", api_key)
        .json(&keenable_request_body(query, max_results))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
}

#[cfg(test)]
mod keenable_tests {
    use super::*;

    #[test]
    fn keenable_request_body_clamps_max_results() {
        assert_eq!(keenable_request_body("rust", 0)["max_results"], 1);
        assert_eq!(keenable_request_body("rust", 5)["max_results"], 5);
        assert_eq!(keenable_request_body("rust", 500)["max_results"], 50);
        assert_eq!(keenable_request_body("rust", 5)["query"], "rust");
    }

    #[test]
    fn keenable_response_parses() {
        let body = r#"{"query":"rust","mode":"pro","results":[
            {"title":"Rust","url":"https://www.rust-lang.org/","snippet":"A language"},
            {"url":"https://doc.rust-lang.org/book/"}
        ]}"#;
        let parsed: KeenableSearchResult = serde_json::from_str(body).unwrap();
        assert_eq!(parsed.results.len(), 2);
        assert_eq!(parsed.results[0].url, "https://www.rust-lang.org/");
        assert_eq!(parsed.results[1].title, "");
    }
}

#[cfg(all(test, feature = "tokio"))]
#[tokio::test]
async fn keenable_zero_top_skips_request() {
    // No request is sent, so an invalid key still returns an empty list.
    let documents = KeenableSearchQuery::new("rust", "not-a-real-key", 0)
        .into_documents()
        .await
        .unwrap();
    assert!(documents.is_empty());
}

#[cfg(all(test, feature = "tokio"))]
#[tokio::test]
async fn keenable_search_result() {
    if let Some(key) = option_env!("KEENABLE_API_KEY") {
        let result = keenable_search(key, "apple inc", 5).await.unwrap();
        println!("{result:#?}");
    }
}

#[cfg(all(test, feature = "tokio"))]
#[tokio::test]
async fn search_result() {
    if let Some(key) = option_env!("SERPER_API_KEY") {
        let result = search(key, "apple inc").await.unwrap();
        println!("{result:#?}");
    }
}
