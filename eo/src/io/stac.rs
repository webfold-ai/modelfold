//! STAC API item search (POST `{api}/search`).

use std::collections::BTreeMap;
use std::io::Read;
use std::time::Duration;

use serde::Deserialize;

use super::IoError;

/// A STAC search: collections, lon/lat bbox, RFC3339 datetime interval and a result limit.
#[derive(Clone, Debug, PartialEq)]
pub struct StacSearch {
    pub api: String,
    pub collections: Vec<String>,
    /// lon/lat: min_lon, min_lat, max_lon, max_lat.
    pub bbox: [f64; 4],
    /// RFC3339 interval, e.g. "2024-06-01T00:00:00Z/2024-08-31T23:59:59Z".
    pub datetime: String,
    pub limit: usize,
}

/// One STAC item: id, acquisition datetime, optional cloud cover and asset hrefs.
#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub id: String,
    pub datetime: String,
    pub cloud_cover: Option<f64>,
    /// Asset key -> href.
    pub assets: BTreeMap<String, String>,
}

#[derive(Deserialize)]
struct SearchResponse {
    #[serde(default)]
    features: Vec<Feature>,
}

#[derive(Deserialize)]
struct Feature {
    id: String,
    #[serde(default)]
    properties: Properties,
    #[serde(default)]
    assets: BTreeMap<String, Asset>,
}

#[derive(Deserialize, Default)]
struct Properties {
    #[serde(default)]
    datetime: Option<String>,
    #[serde(rename = "eo:cloud_cover", default)]
    cloud_cover: Option<f64>,
}

#[derive(Deserialize)]
struct Asset {
    href: String,
}

impl StacSearch {
    /// Run the search and return items sorted by ascending cloud cover (items without cloud cover
    /// go last, in server order).
    pub fn search(&self) -> Result<Vec<Item>, IoError> {
        let url = format!("{}/search", self.api.trim_end_matches('/'));
        let body = serde_json::json!({
            "collections": self.collections,
            "bbox": self.bbox,
            "datetime": self.datetime,
            "limit": self.limit,
        });
        let body = serde_json::to_string(&body).map_err(|e| IoError::Json(e.to_string()))?;
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(60))
            .build();
        let resp = agent
            .post(&url)
            .set("Content-Type", "application/json")
            .set("Accept", "application/geo+json, application/json")
            .send_string(&body)
            .map_err(|e| IoError::Http(format!("POST {url}: {e}")))?;
        let mut text = String::new();
        resp.into_reader()
            .read_to_string(&mut text)
            .map_err(|e| IoError::Http(format!("POST {url}: reading body: {e}")))?;
        parse_items(&text)
    }
}

/// Parse a STAC item-collection (`features`) document and sort by cloud cover.
fn parse_items(text: &str) -> Result<Vec<Item>, IoError> {
    let parsed: SearchResponse =
        serde_json::from_str(text).map_err(|e| IoError::Json(e.to_string()))?;
    let mut items: Vec<Item> = parsed
        .features
        .into_iter()
        .map(|f| Item {
            id: f.id,
            datetime: f.properties.datetime.unwrap_or_default(),
            cloud_cover: f.properties.cloud_cover,
            assets: f.assets.into_iter().map(|(k, a)| (k, a.href)).collect(),
        })
        .collect();
    items.sort_by(|a, b| match (a.cloud_cover, b.cloud_cover) {
        (Some(x), Some(y)) => x.partial_cmp(&y).unwrap_or(std::cmp::Ordering::Equal),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => std::cmp::Ordering::Equal,
    });
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = r#"{
      "type": "FeatureCollection",
      "features": [
        {"id": "b", "properties": {"datetime": "2024-07-01T00:00:00Z", "eo:cloud_cover": 40.5},
         "assets": {"red": {"href": "https://example.invalid/b/B04.tif"}}},
        {"id": "c", "properties": {"datetime": "2024-07-02T00:00:00Z"}, "assets": {}},
        {"id": "a", "properties": {"datetime": "2024-07-03T00:00:00Z", "eo:cloud_cover": 2.25},
         "assets": {"red": {"href": "https://example.invalid/a/B04.tif"}, "nir": {"href": "https://example.invalid/a/B08.tif"}}}
      ]
    }"#;

    #[test]
    fn parses_and_sorts_by_cloud_cover() {
        let items = parse_items(FIXTURE).unwrap();
        let ids: Vec<&str> = items.iter().map(|i| i.id.as_str()).collect();
        assert_eq!(ids, ["a", "b", "c"]);
        assert_eq!(items[0].cloud_cover, Some(2.25));
        assert_eq!(items[2].cloud_cover, None);
        assert_eq!(items[0].assets["nir"], "https://example.invalid/a/B08.tif");
        assert_eq!(items[2].datetime, "2024-07-02T00:00:00Z");
    }

    #[test]
    fn bad_json_is_json_error() {
        assert!(matches!(parse_items("{not json"), Err(IoError::Json(_))));
    }

    /// Serve one HTTP response to a single POST on a loopback port and check the request.
    #[test]
    fn search_posts_to_api_search() {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(sock.try_clone().unwrap());
            let mut line = String::new();
            let mut content_len = 0usize;
            let mut request_line = String::new();
            loop {
                line.clear();
                reader.read_line(&mut line).unwrap();
                if request_line.is_empty() {
                    request_line = line.trim_end().to_string();
                }
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    content_len = v.trim().parse().unwrap();
                }
            }
            let mut body = vec![0u8; content_len];
            reader.read_exact(&mut body).unwrap();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/geo+json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                FIXTURE.len(),
                FIXTURE
            );
            sock.write_all(resp.as_bytes()).unwrap();
            (request_line, String::from_utf8(body).unwrap())
        });

        let search = StacSearch {
            api: format!("http://127.0.0.1:{port}/v1/"),
            collections: vec!["sentinel-2-l2a".into()],
            bbox: [147.0, -43.2, 147.6, -42.7],
            datetime: "2024-06-01T00:00:00Z/2024-08-31T23:59:59Z".into(),
            limit: 3,
        };
        let items = search.search().unwrap();
        let (request_line, body) = server.join().unwrap();
        assert_eq!(request_line, "POST /v1/search HTTP/1.1");
        let sent: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(sent["collections"][0], "sentinel-2-l2a");
        assert_eq!(sent["bbox"][0], 147.0);
        assert_eq!(sent["limit"], 3);
        assert_eq!(
            sent["datetime"],
            "2024-06-01T00:00:00Z/2024-08-31T23:59:59Z"
        );
        assert_eq!(
            items.iter().map(|i| i.id.as_str()).collect::<Vec<_>>(),
            ["a", "b", "c"]
        );
    }
}
