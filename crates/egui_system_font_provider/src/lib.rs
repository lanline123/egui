//! Load system fonts on demand for characters that the fonts installed in egui lack.
//!
//! [`SystemFontProvider`] is an [`epaint::text::FontProvider`] backed by [`fontique`],
//! which uses the operating system's own font fallback (CoreText, DirectWrite, fontconfig,
//! or Android's `fonts.xml`) to find an installed font for a script and locale.
//!
//! ```no_run
//! # let egui_ctx = egui::Context::default();
//! egui_ctx.add_font_provider(std::sync::Arc::new(egui_system_font_provider::SystemFontProvider::new()));
//! ```

use std::{
    collections::HashSet,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use epaint::{
    mutex::Mutex,
    text::{
        FallbackRequest, FontData, FontFamily, FontInsert, FontPriority, FontProvider,
        InsertFontFamily,
    },
};
use fontique::{
    Collection, CollectionOptions, FallbackKey, GenericFamily, Language, QueryFamily, QueryFont,
    QueryStatus, Script, SourceCache, SourceCacheOptions,
};

struct SystemFonts {
    collection: Collection,
    source_cache: SourceCache,
}

/// How long a lookup may wait for a worker that is still enumerating
/// (building the collection and running the naming sweep below).
///
/// Enumerating the system fonts normally takes hundreds of
/// milliseconds, so this is generous headroom, not a target.
/// Before the worker design, a lookup blocked *forever* if the
/// enumeration thread wedged on a pathological font file,
/// taking the whole UI thread (and window) with it (qimu #106).
const ENUM_WAIT: Duration = Duration::from_millis(5_000);

/// How long a lookup may wait for an answer from a worker whose
/// enumeration has finished. A healthy query takes milliseconds.
const QUERY_WAIT: Duration = Duration::from_millis(2_000);

/// Lookups that took longer than this leave a marker in the host
/// trace log (see `epaint::set_trace_hook`), so a slow — but not
/// wedged — call is still visible in the log.
const SLOW_ANSWER: Duration = Duration::from_millis(250);

/// Total worker generations (the initial one plus replacements)
/// a provider will spawn. A safety valve so a pathological
/// machine cannot leak wedged threads without bound; once the
/// budget is spent, the last wedged generation stays current
/// and lookups fail fast (fallback fonts) for the rest of the
/// provider's life.
const MAX_GENERATIONS: u64 = 8;

/// One font lookup, sent to a worker thread.
struct Request {
    cluster: String,
    family: FontFamily,
    locale: Option<Language>,
    reply: mpsc::Sender<Option<FontInsert>>,
}

/// One worker thread and the state the UI thread needs about it.
///
/// The worker owns the font collection outright. All real work —
/// the enumeration, the sweep, and every query — happens there,
/// so nothing on the UI thread can block longer than the bounded
/// waits above.
struct Generation {
    id: u64,
    /// When this generation was spawned; its enumeration deadline
    /// is `born + ENUM_WAIT`.
    born: Instant,
    tx: mpsc::Sender<Request>,
    /// The worker has finished enumerating and serves queries.
    ready: Arc<AtomicBool>,
    /// A lookup has declared this generation wedged. A wedged
    /// generation that is still current is terminal: lookups
    /// fail fast instead of waiting on it again.
    wedged: Arc<AtomicBool>,
    /// The family the naming sweep is force-loading right now.
    /// Read by the UI thread when the enumeration deadline
    /// expires, to name (and then skip) the family it died on.
    sweep_family: Arc<Mutex<Option<String>>>,
    /// This generation has answered a lookup after having been
    /// spawned as a replacement (recovery marker, emitted once).
    recovered: Arc<AtomicBool>,
}

impl Generation {
    /// Spawn the worker thread for a new generation.
    ///
    /// `poisoned_families` are the families whose force-load wedged
    /// an earlier generation; the sweep names them but does not
    /// load them again.
    fn launch(id: u64, poisoned_families: HashSet<String>) -> Self {
        let (tx, rx) = mpsc::channel::<Request>();
        let ready = Arc::new(AtomicBool::new(false));
        let wedged = Arc::new(AtomicBool::new(false));
        let sweep_family = Arc::new(Mutex::new(None));
        let generation = Self {
            id,
            born: Instant::now(),
            tx,
            ready: Arc::clone(&ready),
            wedged: Arc::clone(&wedged),
            sweep_family: Arc::clone(&sweep_family),
            recovered: Arc::new(AtomicBool::new(false)),
        };
        let spawned = std::thread::Builder::new()
            .name("egui_system_font_provider".into())
            .spawn(move || worker_main(rx, ready, sweep_family, poisoned_families));
        if spawned.is_err() {
            // Nowhere to run the enumeration: fail fast forever
            // rather than block a lookup on a channel nobody reads.
            generation.wedged.store(true, Ordering::SeqCst);
        }
        generation
    }
}

/// State shared by all generations of one provider.
struct Shared {
    current: Mutex<Generation>,
    next_id: AtomicU64,
    /// Characters whose lookup wedged a worker. A wedged worker is
    /// stuck inside fontique with that character's query, so the
    /// character is never handed to a worker again; it renders
    /// with the fallback font for the rest of the provider's life.
    poisoned_chars: Mutex<HashSet<char>>,
    /// Families whose force-load wedged a worker during the
    /// naming sweep; replacement sweeps skip loading them.
    poisoned_families: Mutex<HashSet<String>>,
}

/// The worker thread's body: enumerate, sweep, then serve lookups.
fn worker_main(
    rx: mpsc::Receiver<Request>,
    ready: Arc<AtomicBool>,
    sweep_family: Arc<Mutex<Option<String>>>,
    poisoned_families: HashSet<String>,
) {
    let start = Instant::now();
    trace_marker("editor.font enum begin");
    let mut fonts = load_system_fonts();

    // Naming sweep: force-load every family once, here on the
    // worker thread. Loading a family is when fontique actually
    // parses the font files (the collection itself only collects
    // family names), so a pathological font file wedges *this*
    // thread — where the per-family marker below names it — and
    // not a later query on the UI thread. The loads are cached
    // inside the collection, so queries afterwards do the same
    // lookups as before, just against warm data.
    let names: Vec<String> = fonts
        .collection
        .family_names()
        .map(str::to_owned)
        .collect();
    let total = names.len();
    for (i, name) in names.iter().enumerate() {
        if poisoned_families.contains(name) {
            if epaint::trace_hook_installed() {
                epaint::trace(&format!(
                    "editor.font enum font {}/{} family={:?} skipped (wedged a previous worker)",
                    i + 1,
                    total,
                    name
                ));
            }
            continue;
        }
        *sweep_family.lock() = Some(name.clone());
        if epaint::trace_hook_installed() {
            epaint::trace(&format!(
                "editor.font enum font {}/{} family={:?}",
                i + 1,
                total,
                name
            ));
        }
        let _ = fonts.collection.family_by_name(name);
    }
    *sweep_family.lock() = None;
    ready.store(true, Ordering::SeqCst);
    if epaint::trace_hook_installed() {
        epaint::trace(&format!(
            "editor.font enum end families={} elapsed_ms={}",
            total,
            start.elapsed().as_millis()
        ));
    }

    while let Ok(request) = rx.recv() {
        let lookup = FallbackRequest {
            cluster: &request.cluster,
            family: &request.family,
        };
        let answer = query_system_font(&mut fonts, request.locale.as_ref(), &lookup);
        // The caller may have given up on us (bounded wait);
        // a failed send is expected then, not an error.
        let _ = request.reply.send(answer);
    }
}

/// Emit one marker to the host trace hook, if one is installed.
/// Without a hook this is a single atomic load.
fn trace_marker(msg: &str) {
    if epaint::trace_hook_installed() {
        epaint::trace(msg);
    }
}

/// Finds installed system fonts for characters that the egui fonts lack.
///
/// Uses the operating system's own font fallback via [`fontique`],
/// so e.g. 日本語 gets a Japanese font and العربية an Arabic font.
/// The font files are memory-mapped, not copied.
///
/// Enumerating the system fonts can take hundreds of milliseconds,
/// so [`Self::new`] starts doing that on a background worker thread.
/// A lookup before it is done waits for it — but only up to a
/// bounded deadline: if the worker wedges on a pathological font
/// file, the lookup gives up and returns `None` (the character
/// renders with the fallback font), a replacement worker takes
/// over, and the wedged character/family is skipped from then on.
/// The UI thread can never be taken down by a system font again.
pub struct SystemFontProvider {
    shared: Arc<Shared>,
    locale: Option<Language>,
}

impl Default for SystemFontProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemFontProvider {
    /// Start enumerating the system fonts on a background worker thread.
    ///
    /// Uses the system locale to pick between fonts (see [`Self::with_locale`]).
    pub fn new() -> Self {
        Self {
            shared: Arc::new(Shared {
                current: Mutex::new(Generation::launch(0, HashSet::new())),
                next_id: AtomicU64::new(1),
                poisoned_chars: Mutex::new(HashSet::new()),
                poisoned_families: Mutex::new(HashSet::new()),
            }),
            locale: sys_locale::get_locale().and_then(|locale| parse_locale(&locale)),
        }
    }

    /// The locale used to pick between fonts for the same script,
    /// e.g. between a Japanese and a Simplified Chinese font for CJK ideographs.
    ///
    /// A BCP-47 language tag like `"ja"` or `"zh-Hans"`, or `None` for the platform default.
    ///
    /// Default: the system locale.
    #[inline]
    pub fn with_locale(mut self, locale: Option<&str>) -> Self {
        self.locale = locale.and_then(parse_locale);
        self
    }

    /// Ask the current worker generation for a font, with a bounded wait.
    ///
    /// Returns `None` (outer) when no answer could be had — the
    /// generation is wedged or terminally latched — and
    /// `Some(answer)` otherwise.
    fn ask_worker(
        &self,
        cluster: &str,
        family: &FontFamily,
        base_char: char,
    ) -> Option<Option<FontInsert>> {
        let handle = self.shared.current.lock().clone_handle();
        if handle.wedged.load(Ordering::SeqCst) {
            // Terminally latched (replacement budget spent):
            // never wait on a wedged worker again.
            return None;
        }
        let (reply_tx, reply_rx) = mpsc::channel();
        let request = Request {
            cluster: cluster.to_owned(),
            family: family.clone(),
            locale: self.locale.clone(),
            reply: reply_tx,
        };
        if handle.tx.send(request).is_err() {
            // The worker is gone (panicked): same handling as a wedge.
            self.declare_wedge(&handle, base_char);
            return None;
        }
        // The wait is bounded by what the worker still owes us:
        // the rest of its enumeration deadline while it is not
        // ready, the query bound once it is.
        let wait = if handle.ready.load(Ordering::SeqCst) {
            QUERY_WAIT
        } else {
            ENUM_WAIT.saturating_sub(handle.born.elapsed())
        };
        match reply_rx.recv_timeout(wait) {
            Ok(answer) => {
                if handle.id > 0 && !handle.recovered.swap(true, Ordering::SeqCst) {
                    trace_marker(&format!(
                        "editor.font sysfont recovered gen={}",
                        handle.id
                    ));
                }
                Some(answer)
            }
            Err(_) => {
                self.declare_wedge(&handle, base_char);
                None
            }
        }
    }

    /// Declare a generation wedged and arrange its replacement.
    ///
    /// Idempotent per generation: only the first caller acts.
    fn declare_wedge(&self, handle: &GenerationHandle, base_char: char) {
        if handle.wedged.swap(true, Ordering::SeqCst) {
            return;
        }
        if handle.ready.load(Ordering::SeqCst) {
            // Query-phase wedge: the worker is stuck inside this
            // character's lookup. The character is poison from now
            // on; a fresh worker (enumeration is unaffected) takes
            // over for everything else.
            self.shared.poisoned_chars.lock().insert(base_char);
            if epaint::trace_hook_installed() {
                epaint::trace(&format!(
                    "editor.font sysfont wedged gen={} phase=query cluster={:?}",
                    handle.id, base_char
                ));
            }
        } else {
            // Enumeration-phase wedge: the sweep's current family
            // is the one it died on. Name it, and make the
            // replacement's sweep skip loading it.
            let last_family = handle.sweep_family.lock().take();
            if let Some(family) = &last_family {
                self.shared.poisoned_families.lock().insert(family.clone());
            }
            if epaint::trace_hook_installed() {
                epaint::trace(&format!(
                    "editor.font sysfont wedged gen={} phase=enum last_family={:?}",
                    handle.id, last_family
                ));
            }
        }
        // Spawn the replacement, budget permitting. If the budget
        // is spent, the wedged generation stays current and
        // `ask_worker` fails fast on it from now on.
        let next = self.shared.next_id.load(Ordering::SeqCst);
        if next > MAX_GENERATIONS {
            return;
        }
        self.shared.next_id.store(next + 1, Ordering::SeqCst);
        let replacement = Generation::launch(
            next,
            self.shared.poisoned_families.lock().clone(),
        );
        let mut current = self.shared.current.lock();
        if current.id == handle.id {
            *current = replacement;
        }
    }
}

/// A cheap snapshot of a [`Generation`] (channel sender plus the
/// shared flags), so lookups never hold the provider lock while
/// they wait.
struct GenerationHandle {
    id: u64,
    born: Instant,
    tx: mpsc::Sender<Request>,
    ready: Arc<AtomicBool>,
    wedged: Arc<AtomicBool>,
    sweep_family: Arc<Mutex<Option<String>>>,
    recovered: Arc<AtomicBool>,
}

impl Generation {
    fn clone_handle(&self) -> GenerationHandle {
        GenerationHandle {
            id: self.id,
            born: self.born,
            tx: self.tx.clone(),
            ready: Arc::clone(&self.ready),
            wedged: Arc::clone(&self.wedged),
            sweep_family: Arc::clone(&self.sweep_family),
            recovered: Arc::clone(&self.recovered),
        }
    }
}

fn parse_locale(locale: &str) -> Option<Language> {
    match Language::parse(locale) {
        Ok(language) => Some(language),
        Err(err) => {
            log::warn!("Failed to parse locale {locale:?}: {err:?}");
            None
        }
    }
}

fn load_system_fonts() -> SystemFonts {
    let start = std::time::Instant::now();
    let collection = Collection::new(CollectionOptions {
        shared: false,
        system_fonts: true,
    });
    log::debug!("Enumerated system fonts in {:?}", start.elapsed());
    SystemFonts {
        collection,
        source_cache: SourceCache::new(SourceCacheOptions::default()),
    }
}

impl FontProvider for SystemFontProvider {
    fn font_for(&self, request: &FallbackRequest<'_>) -> Option<FontInsert> {
        let FallbackRequest { cluster, family } = request;
        let base_char = cluster.chars().next()?;

        if self.shared.poisoned_chars.lock().contains(&base_char) {
            // This character wedged a worker before; never hand
            // it to one again.
            if epaint::trace_hook_installed() {
                epaint::trace(&format!(
                    "editor.font sysfont skip cluster={cluster:?} (wedged a worker before)"
                ));
            }
            return None;
        }

        let start = Instant::now();
        let answer = self.ask_worker(cluster, family, base_char)?;
        if start.elapsed() >= SLOW_ANSWER && epaint::trace_hook_installed() {
            epaint::trace(&format!(
                "editor.font sysfont slow elapsed_ms={} family={family:?} cluster={cluster:?} hit={}",
                start.elapsed().as_millis(),
                answer.is_some()
            ));
        }
        answer
    }
}

/// The lookup itself, run on the worker thread.
///
/// This is the pre-worker `font_for` body, unchanged: same generic
/// families, same script/locale fallback order, same result.
fn query_system_font(
    fonts: &mut SystemFonts,
    locale: Option<&Language>,
    request: &FallbackRequest<'_>,
) -> Option<FontInsert> {
    let FallbackRequest { cluster, family } = request;
    let base_char = cluster.chars().next()?;

    let SystemFonts {
        collection,
        source_cache,
    } = fonts;

    let generic = match family {
        FontFamily::Monospace => GenericFamily::Monospace,
        FontFamily::Proportional | FontFamily::Name(_) => GenericFamily::SansSerif,
    };

    let font = if let Some(script) = script_of(base_char) {
        // The fallback for a script may be a single font for one locale,
        // e.g. a Japanese font for Han, which lacks many Simplified Chinese characters.
        // So if it can't render the char, try the other locales of the script:
        // TODO(https://github.com/linebender/parley/issues/644): remove `other_locales`
        // once fontique falls back per char (https://github.com/linebender/parley/pull/689).
        core::iter::chain([locale], other_locales(script).iter().map(Some))
            .find_map(|locale| {
                let mut query = collection.query(source_cache);
                query.set_families([QueryFamily::Generic(generic)]);
                query.set_fallbacks(fallback_key(script, locale));
                find_font(&mut query, base_char)
            })
    } else {
        // Punctuation, symbols, emoji, etc. belong to no script, so there is no fallback for them.
        // Try the generic families instead.
        let mut query = collection.query(source_cache);
        query.set_families(
            [
                generic,
                GenericFamily::SystemUi,
                GenericFamily::Emoji,
                GenericFamily::Math,
                GenericFamily::Serif,
                GenericFamily::Monospace,
            ]
            .map(QueryFamily::Generic),
        );
        find_font(&mut query, base_char)
    }?;

    let family_name = collection.family_name(font.family.0).unwrap_or("unknown");
    let name = format!("system:{family_name}:{}:{}", font.family.1, font.index);
    log::debug!("Using {name:?} for {base_char:?}");

    let (blob, _blob_id) = font.blob.into_raw_parts();
    Some(FontInsert {
        name,
        data: FontData::from_blob(blob, font.index),
        families: vec![InsertFontFamily {
            family: (*family).clone(),
            priority: FontPriority::Lowest,
        }],
    })
}

/// The first font in the query that can render `c`.
fn find_font(query: &mut fontique::Query<'_>, c: char) -> Option<QueryFont> {
    let mut found = None;
    query.matches_with(|font| {
        if can_render(font, c) {
            found = Some(font.clone());
            QueryStatus::Stop
        } else {
            QueryStatus::Continue
        }
    });
    found
}

const HAN: Script = Script::from_bytes(*b"Hani");

/// The locales of the Han fonts, starting with Simplified Chinese.
///
/// Simplified Chinese is `zh-SG` rather than `zh-CN`, because fontique treats `zh-CN`
/// as the default Han locale. Its font is whatever the first locale-less Han lookup returned,
/// which every `Query::set_fallbacks` does, so it is often the Japanese font.
static HAN_LOCALES: std::sync::LazyLock<Vec<Language>> = std::sync::LazyLock::new(|| {
    ["zh-SG", "zh-TW", "ja", "ko"]
        .iter()
        .filter_map(|locale| Language::parse(locale).ok())
        .collect()
});

/// The fallback key for a script and locale, avoiding fontique's default Han locale (see [`HAN_LOCALES`]).
fn fallback_key(script: Script, locale: Option<&Language>) -> FallbackKey {
    let locale = match locale {
        Some(locale) if script == HAN && is_simplified_chinese(locale) => HAN_LOCALES.first(),
        locale => locale,
    };
    FallbackKey::new(script, locale)
}

/// Is this a Simplified Chinese locale, like `zh`, `zh-CN` or `zh-Hans`?
///
/// Mirrors how fontique picks between Simplified and Traditional Chinese.
fn is_simplified_chinese(locale: &Language) -> bool {
    locale.language() == "zh"
        && locale.script() != Some("Hant")
        && !matches!(locale.region(), Some("HK" | "TW" | "MO"))
}

/// Locales to try for a script when the fallback for the preferred locale lacks a char.
///
/// Only Han needs this: its fonts are per locale, and each covers a different set of characters.
fn other_locales(script: Script) -> &'static [Language] {
    if script == HAN { &HAN_LOCALES } else { &[] }
}

/// The script of a character, or `None` for characters shared between scripts (punctuation, symbols, …).
fn script_of(c: char) -> Option<Script> {
    use unicode_script::UnicodeScript as _;

    match c.script() {
        unicode_script::Script::Common
        | unicode_script::Script::Inherited
        | unicode_script::Script::Unknown => None,
        script => Script::parse(script.short_name()).ok(),
    }
}

/// Does the font have a glyph for the character that epaint can render?
///
/// That is an outline, a bitmap (`sbix`, `CBDT`), or a `COLR` glyph.
fn can_render(font: &QueryFont, c: char) -> bool {
    use skrifa::MetadataProvider as _;

    let Some(glyph_id) = font.charmap().and_then(|charmap| charmap.map(c)) else {
        return false;
    };
    let glyph_id = skrifa::GlyphId::new(glyph_id);
    if glyph_id == skrifa::GlyphId::NOTDEF {
        return false;
    }
    let Ok(font_ref) = skrifa::FontRef::from_index(font.blob.as_ref(), font.index) else {
        return false;
    };
    font_ref.outline_glyphs().get(glyph_id).is_some()
        || font_ref.color_glyphs().get(glyph_id).is_some()
        || font_ref
            .bitmap_strikes()
            .glyph_for_size(skrifa::instance::Size::unscaled(), glyph_id)
            .is_some()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn scripts() {
        assert_eq!(script_of('a'), Some(Script::from_bytes(*b"Latn")));
        assert_eq!(script_of('日'), Some(Script::from_bytes(*b"Hani")));
        assert_eq!(script_of('ع'), Some(Script::from_bytes(*b"Arab")));
        assert_eq!(script_of('1'), None);
        assert_eq!(script_of('⌥'), None);
        assert_eq!(script_of('\u{0301}'), None); // combining acute accent
    }

    #[test]
    #[ignore = "Depends on which fonts are installed on this machine"]
    #[expect(clippy::print_stdout)]
    fn finds_system_fonts() {
        let provider = SystemFontProvider::new();
        for (c, script) in [
            ('日', "CJK"),
            ('ع', "Arabic"),
            ('א', "Hebrew"),
            ('क', "Devanagari"),
            ('ก', "Thai"),
            ('⌥', "Symbol"),
        ] {
            let cluster = c.to_string();
            let request = FallbackRequest {
                cluster: &cluster,
                family: &FontFamily::Proportional,
            };
            let Some(insert) = provider.font_for(&request) else {
                panic!("No system font for {script} {c:?}");
            };
            println!("{script} {c:?}: {}", insert.name);
            assert!(insert.name.starts_with("system:"));
        }
    }

    #[test]
    fn simplified_chinese_locales() {
        let is_simplified = |locale| is_simplified_chinese(&Language::parse(locale).unwrap());
        for locale in ["zh", "zh-CN", "zh-Hans", "zh-Hans-CN", "zh-SG"] {
            assert!(is_simplified(locale), "{locale}");
        }
        for locale in ["zh-TW", "zh-HK", "zh-MO", "zh-Hant", "ja", "ko", "de-DE"] {
            assert!(!is_simplified(locale), "{locale}");
        }
    }

    /// A `zh-CN` locale should get a Chinese font for characters shared with Japanese,
    /// even after fontique has looked up Han without a locale.
    #[test]
    #[ignore = "Depends on which fonts are installed on this machine"]
    #[expect(clippy::print_stdout)]
    fn zh_cn_locale_prefers_chinese_font() {
        let provider = SystemFontProvider::new().with_locale(Some("zh-CN"));
        let ja_provider = SystemFontProvider::new().with_locale(Some("ja"));
        let font_name = |provider: &SystemFontProvider, c: char| {
            let cluster = c.to_string();
            let request = FallbackRequest {
                cluster: &cluster,
                family: &FontFamily::Proportional,
            };
            provider.font_for(&request).unwrap().name
        };

        // Each of these does a locale-less Han lookup in fontique:
        for c in ['ก', '한'] {
            font_name(&provider, c);
        }
        let zh = font_name(&provider, '直');
        let ja = font_name(&ja_provider, '直');
        println!("zh-CN: {zh}, ja: {ja}");
        assert_ne!(zh, ja, "zh-CN should not get the Japanese font");
    }

    /// With a non-CJK locale, the Han fallback may be a Japanese font,
    /// which lacks many Simplified and Traditional Chinese characters.
    ///
    /// Other scripts are looked up first, because that changes what fontique returns for Han.
    #[test]
    #[ignore = "Depends on which fonts are installed on this machine"]
    #[expect(clippy::print_stdout)]
    fn finds_chinese_chars_with_non_cjk_locale() {
        let provider = SystemFontProvider::new().with_locale(Some("de-DE"));
        for c in ['ไ', '한', 'م', 'न', '这', '还', '測', '個'] {
            let cluster = c.to_string();
            let request = FallbackRequest {
                cluster: &cluster,
                family: &FontFamily::Proportional,
            };
            let Some(insert) = provider.font_for(&request) else {
                panic!("No system font for {c:?}");
            };
            println!("{c:?}: {}", insert.name);
        }
    }

    #[test]
    #[ignore = "Depends on which fonts are installed on this machine"]
    fn renders_cjk_through_egui_context() {
        let ctx = egui::Context::default();
        let font_id = egui::FontId::proportional(14.0);
        let mut output = ctx.run_ui(Default::default(), |ui| {
            ui.fonts_mut(|fonts| assert!(!fonts.has_glyph(&font_id, '日')));
        });
        output.textures_delta.clear();

        ctx.add_font_provider(Arc::new(SystemFontProvider::new()));
        let mut output = ctx.run_ui(Default::default(), |ui| {
            ui.fonts_mut(|fonts| assert!(fonts.has_glyph(&font_id, '日')));
            assert_eq!(ui.fonts(|fonts| fonts.discovered_fonts().len()), 1);
        });
        output.textures_delta.clear();
    }
}
