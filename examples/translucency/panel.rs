//! The settings panel on the right, the bar of places to look from at the
//! bottom, and keeping both in step with the values being tuned.
//!
//! The values in [`TranslucencyWorld`] are the only state of the world: a
//! change of a widget writes them, and the `show_` systems write every widget
//! back from them, so resetting a setting never disagrees with what the
//! panel shows. The material the settings of a material apply to is a choice
//! of the panel, not of the world, so picking one changes nothing in the
//! world.

use bevy::{
    feathers::{
        constants::icons,
        controls::{
            list_rows_from_strings, ButtonVariant, FeathersButton, FeathersSelect,
            FeathersToolButton, OptionIndex,
        },
        dark_theme::create_dark_theme,
        display::{caption, icon, label, label_dim, label_small},
        rounded_corners::RoundedCorners,
        theme::{ThemeBackgroundColor, UiTheme},
        tokens, FeathersPlugins,
    },
    picking::hover::Hovered,
    prelude::*,
    ui::Selected,
    ui_widgets::{Activate, SetSelected, ValueChange},
    window::{CursorOptions, PrimaryWindow},
};

use crate::{
    scene::Place,
    settings::{Glass, Settings, Tab, SETTINGS},
    walker::{mouse, move_camera, Walker},
    TranslucencyWorld,
};

pub struct PanelPlugin;

impl Plugin for PanelPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(FeathersPlugins)
            .insert_resource(UiTheme(create_dark_theme()))
            .init_resource::<Panel>()
            .add_systems(Startup, spawn_panel)
            .add_systems(
                Update,
                (
                    keys,
                    explain_hovered,
                    (show_options, show_changes).run_if(
                        resource_changed::<TranslucencyWorld>
                            .or_eager(resource_changed::<Panel>),
                    ),
                    show_tab,
                    show_places,
                    show_texts,
                    capture_mouse,
                )
                    .chain(),
            )
            .add_observer(option_picked)
            .add_observer(segment_pressed)
            .add_observer(reset_pressed)
            .add_observer(tab_pressed)
            .add_observer(place_pressed)
            .add_observer(reset_all_pressed);
    }
}

/// What the panel shows, apart from the values themselves.
#[derive(Resource, Default)]
pub struct Panel {
    tab: Tab,
    /// The material the settings of a material apply to.
    glass: Option<Glass>,
    /// The setting the pointer was last over, which the box under the
    /// settings explains.
    explained: Option<usize>,
    hidden: bool,
}

impl Panel {
    fn glass(&self) -> Glass {
        self.glass.unwrap_or(Glass::Leaves)
    }
}

// --- Marker components ----------------------------------------------------------

/// The panel or the places bar: H hides them, and a click on them doesn't
/// capture the mouse.
#[derive(Component, Default, Clone)]
struct Overlay;

/// The row of the setting at this index in [`SETTINGS`].
#[derive(Component, Default, Clone, Copy)]
struct RowOf(usize);

/// The row that picks the material, shown on a tab with settings of a
/// material.
#[derive(Component, Default, Clone, Copy)]
struct PickerRow;

/// The drop-down list that picks the material.
#[derive(Component, Default, Clone, Copy)]
struct Picker;

/// The dot that shows the setting differs from its default.
#[derive(Component, Default, Clone, Copy)]
struct DotOf(usize);

/// The button that resets the setting to its default.
#[derive(Component, Default, Clone, Copy)]
struct ResetOf(usize);

#[derive(Component, Default, Clone, Copy)]
struct SelectOf(usize);

/// One of the option buttons of a setting, side by side: the setting, then
/// the option.
#[derive(Component, Default, Clone, Copy)]
struct SegmentOf(usize, usize);

/// A tab button, by index in [`Tab::ALL`].
#[derive(Component, Default, Clone, Copy)]
struct TabButton(usize);

/// A place button, by index in [`Place::ALL`].
#[derive(Component, Default, Clone, Copy)]
struct PlaceButton(usize);

/// The line under a place button, shown when the explained setting is best
/// seen from that place.
#[derive(Component, Default, Clone, Copy)]
struct HintOf(usize);

#[derive(Component, Default, Clone)]
struct ResetAllButton;

/// A text in the panel that changes, by what it shows.
#[derive(Component, Default, Clone, Copy, PartialEq, Debug)]
enum PanelText {
    /// What the settings of the chosen tab are about.
    #[default]
    Subtitle,
    /// The name of the explained setting.
    Name,
    /// What it sets, as written in Rust.
    Rust,
    /// What it does.
    About,
    /// Its default, and where to see it.
    Where,
    /// What a change to it redoes.
    Applies,
}

/// The coloured box behind [`PanelText::Applies`].
#[derive(Component, Default, Clone)]
struct Badge;

// --- Building the panel ---------------------------------------------------------

const PANEL_WIDTH: f32 = 330.0;
const LABEL_WIDTH: f32 = 96.0;
const CHANGED: Color = Color::srgb(0.98, 0.72, 0.25);

fn spawn_panel(mut commands: Commands, world: Res<TranslucencyWorld>) {
    commands.spawn_scene(panel(&world.settings));
    commands.spawn_scene(places_bar());
}

fn panel(settings: &Settings) -> impl Scene {
    let tabs: Vec<Box<dyn SceneList>> = Tab::ALL
        .iter()
        .enumerate()
        .map(|(index, tab)| -> Box<dyn SceneList> {
            let text = tab.label();
            let corners = segment_corners(index, Tab::ALL.len());
            let variant = ButtonVariant::selected(index == 0);
            bsn! {
                @FeathersButton {
                    @caption: bsn! { @caption(text) },
                    @corners: {corners},
                    @variant: {variant},
                }
                Node { flex_grow: 1.0 }
                TabButton(index)
            }
            .into()
        })
        .collect();
    let tabs: Box<dyn SceneList> = Box::new(tabs);
    let rows: Vec<Box<dyn SceneList>> = (0..SETTINGS.len())
        .map(|index| setting_row(index, settings))
        .collect();
    let rows: Box<dyn SceneList> = Box::new(rows);
    let materials =
        list_rows_from_strings(Glass::ALL.iter().map(|glass| glass.label()), Some(0));
    let subtitle = Tab::Faces.subtitle();
    bsn! {
        Node {
            position_type: PositionType::Absolute,
            top: px(8),
            right: px(8),
            width: px(PANEL_WIDTH),
            flex_direction: FlexDirection::Column,
            row_gap: px(6),
            padding: px(10),
            border_radius: px(6),
        }
        ThemeBackgroundColor(tokens::WINDOW_BG)
        Overlay
        Hovered
        Children [
            Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                justify_content: JustifyContent::SpaceBetween,
            }
            Children [
                @label("Translucency")
                --
                @label_dim("H hides the panel")
            ]
            --
            Node { flex_direction: FlexDirection::Row, column_gap: px(1) }
            Children [ {tabs} ]
            --
            @label_dim(subtitle) PanelText::Subtitle
            --
            Node {
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: px(6),
            }
            PickerRow
            Children [
                Node { width: px(6), flex_shrink: 0.0 }
                --
                @label("Material")
                Node { width: px(LABEL_WIDTH), flex_shrink: 0.0 }
                --
                @FeathersSelect { @options: {materials} }
                Node { flex_grow: 1.0 }
                Picker
            ]
            --
            Node { flex_direction: FlexDirection::Column, row_gap: px(4) }
            Children [ {rows} ]
            --
            Node {
                flex_direction: FlexDirection::Column,
                row_gap: px(3),
                min_height: px(132),
                padding: UiRect::top(px(8)),
                border: UiRect::top(px(1)),
            }
            BorderColor::all(Color::srgba(1.0, 1.0, 1.0, 0.12))
            Children [
                Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: px(8),
                }
                Children [
                    @label("") PanelText::Name
                    --
                    Node {
                        padding: UiRect::axes(px(6), px(1)),
                        border_radius: px(3),
                    }
                    BackgroundColor(Color::NONE)
                    Badge
                    Children [ @label_small("") PanelText::Applies ]
                ]
                --
                @label_dim("") PanelText::Rust
                --
                @label_dim("") PanelText::About
                --
                @label_small("") PanelText::Where
            ]
            --
            Node {
                flex_direction: FlexDirection::Row,
                padding: UiRect::top(px(8)),
                border: UiRect::top(px(1)),
            }
            BorderColor::all(Color::srgba(1.0, 1.0, 1.0, 0.12))
            Children [
                @FeathersButton { @caption: bsn! { @caption("Reset all") } }
                Node { flex_grow: 1.0 }
                ResetAllButton
            ]
        ]
    }
}

/// Rounds the outer corners of a row of `count` buttons side by side.
fn segment_corners(index: usize, count: usize) -> RoundedCorners {
    match index {
        0 => RoundedCorners::Left,
        last if last + 1 == count => RoundedCorners::Right,
        _ => RoundedCorners::None,
    }
}

/// The row of a setting: a dot when it differs from its default, its name,
/// its options and a button to reset it.
fn setting_row(index: usize, settings: &Settings) -> Box<dyn SceneList> {
    let setting = &SETTINGS[index];
    let name = setting.label;
    let chosen = setting.get(settings, Glass::Leaves);
    let control: Box<dyn SceneList> = if setting.options.len() <= 3 {
        let buttons: Vec<Box<dyn SceneList>> = setting
            .options
            .iter()
            .enumerate()
            .map(|(option, text)| -> Box<dyn SceneList> {
                let text = *text;
                let corners = segment_corners(option, setting.options.len());
                let variant = ButtonVariant::selected(option == chosen);
                bsn! {
                    @FeathersButton {
                        @caption: bsn! { @caption(text) },
                        @corners: {corners},
                        @variant: {variant},
                    }
                    Node { flex_grow: 1.0 }
                    SegmentOf(index, option)
                }
                .into()
            })
            .collect();
        let buttons: Box<dyn SceneList> = Box::new(buttons);
        bsn! {
            Node { flex_grow: 1.0, column_gap: px(1) }
            Children [ {buttons} ]
        }
        .into()
    } else {
        let rows = list_rows_from_strings(setting.options.iter(), Some(chosen));
        bsn! {
            @FeathersSelect { @options: {rows} }
            Node { flex_grow: 1.0 }
            SelectOf(index)
        }
        .into()
    };
    bsn! {
        Node {
            flex_direction: FlexDirection::Row,
            align_items: AlignItems::Center,
            column_gap: px(6),
        }
        RowOf(index)
        Hovered
        Children [
            Node {
                width: px(6),
                height: px(6),
                flex_shrink: 0.0,
                border_radius: BorderRadius::MAX,
            }
            BackgroundColor(Color::NONE)
            DotOf(index)
            --
            @label(name)
            Node { width: px(LABEL_WIDTH), flex_shrink: 0.0 }
            --
            Node { flex_grow: 1.0, flex_direction: FlexDirection::Row }
            Children [ {control} ]
            --
            @FeathersToolButton {
                @caption: bsn! { @icon(icons::X) },
                @variant: ButtonVariant::Plain,
            }
            Visibility::Hidden
            ResetOf(index)
        ]
    }
    .into()
}

fn places_bar() -> impl Scene {
    let buttons: Vec<Box<dyn SceneList>> = Place::ALL
        .iter()
        .enumerate()
        .map(|(index, place)| -> Box<dyn SceneList> {
            let text = format!("{} {}", place.key(), place.name());
            bsn! {
                Node { flex_direction: FlexDirection::Column, row_gap: px(3) }
                Children [
                    @FeathersButton { @caption: bsn! { @caption(text) } }
                    PlaceButton(index)
                    --
                    Node { height: px(3), border_radius: px(2) }
                    ThemeBackgroundColor(tokens::BUTTON_PRIMARY_BG)
                    Visibility::Hidden
                    HintOf(index)
                ]
            }
            .into()
        })
        .collect();
    let buttons: Box<dyn SceneList> = Box::new(buttons);
    bsn! {
        Node {
            position_type: PositionType::Absolute,
            left: px(8),
            bottom: px(8),
            flex_direction: FlexDirection::Column,
            row_gap: px(6),
            padding: px(8),
            border_radius: px(6),
        }
        ThemeBackgroundColor(tokens::WINDOW_BG)
        Overlay
        Hovered
        Children [
            @label_dim("Places to fly to. Click the world to look around, Esc frees the mouse. WASD walks, Space jumps, F flies.")
            --
            Node { flex_direction: FlexDirection::Row, column_gap: px(4) }
            Children [ {buttons} ]
        ]
    }
}

// --- Turning settings -----------------------------------------------------------

/// Chooses `option` of the setting at `index`, if that changes anything.
///
/// It takes the `ResMut` itself, since reaching the config through it as
/// `&mut` would mark the resource changed before any comparison.
fn apply(
    world: &mut ResMut<TranslucencyWorld>,
    panel: &mut Panel,
    index: usize,
    option: usize,
) {
    panel.explained = Some(index);
    let mut settings = world.settings.clone();
    SETTINGS[index].set(&mut settings, panel.glass(), option);
    // Writing only on a real change keeps the config resource unchanged, so
    // the crate does nothing.
    if settings != world.settings {
        world.settings = settings;
    }
}

fn option_picked(
    change: On<ValueChange<Entity>>,
    selects: Query<&SelectOf>,
    pickers: Query<(), With<Picker>>,
    options: Query<&OptionIndex>,
    mut panel: ResMut<Panel>,
    mut world: ResMut<TranslucencyWorld>,
) {
    let Ok(&OptionIndex(option)) = options.get(change.value) else {
        return;
    };
    if pickers.contains(change.event_target()) {
        panel.glass = Some(Glass::ALL[option]);
        panel.explained = None;
    } else if let Ok(&SelectOf(index)) = selects.get(change.event_target()) {
        apply(&mut world, &mut panel, index, option);
    }
}

fn segment_pressed(
    activate: On<Activate>,
    segments: Query<&SegmentOf>,
    mut panel: ResMut<Panel>,
    mut world: ResMut<TranslucencyWorld>,
) {
    if let Ok(&SegmentOf(index, option)) = segments.get(activate.event_target()) {
        apply(&mut world, &mut panel, index, option);
    }
}

fn reset_pressed(
    activate: On<Activate>,
    resets: Query<&ResetOf>,
    mut panel: ResMut<Panel>,
    mut world: ResMut<TranslucencyWorld>,
) {
    if let Ok(&ResetOf(index)) = resets.get(activate.event_target()) {
        let option = SETTINGS[index].get(&Settings::default(), panel.glass());
        apply(&mut world, &mut panel, index, option);
    }
}

fn reset_all_pressed(
    activate: On<Activate>,
    buttons: Query<(), With<ResetAllButton>>,
    mut world: ResMut<TranslucencyWorld>,
) {
    if buttons.contains(activate.event_target()) && world.settings != default() {
        world.settings = default();
    }
}

fn tab_pressed(
    activate: On<Activate>,
    tabs: Query<&TabButton>,
    mut panel: ResMut<Panel>,
) {
    if let Ok(&TabButton(index)) = tabs.get(activate.event_target()) {
        panel.tab = Tab::ALL[index];
    }
}

fn place_pressed(
    activate: On<Activate>,
    places: Query<&PlaceButton>,
    mut cameras: Query<(&mut Transform, &mut Walker)>,
) {
    if let Ok(&PlaceButton(index)) = places.get(activate.event_target()) {
        move_camera(Place::ALL[index], &mut cameras);
    }
}

/// H hides the panel, and the number keys move the camera to the places.
fn keys(
    keys: Res<ButtonInput<KeyCode>>,
    mut panel: ResMut<Panel>,
    mut cameras: Query<(&mut Transform, &mut Walker)>,
) {
    if keys.just_pressed(KeyCode::KeyH) {
        panel.hidden = !panel.hidden;
    }
    // One key per place, so a place added without a key doesn't compile.
    const DIGITS: [KeyCode; Place::ALL.len()] = [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
        KeyCode::Digit8,
    ];
    for (place, key) in Place::ALL.into_iter().zip(DIGITS) {
        if keys.just_pressed(key) {
            move_camera(place, &mut cameras);
        }
    }
}

fn explain_hovered(
    rows: Query<(&RowOf, &Hovered), Changed<Hovered>>,
    mut panel: ResMut<Panel>,
) {
    for (&RowOf(index), hovered) in &rows {
        if hovered.get() && panel.explained != Some(index) {
            panel.explained = Some(index);
        }
    }
}

// --- Showing the values ---------------------------------------------------------

/// Highlights the chosen option of every setting, for the picked material.
fn show_options(
    world: Res<TranslucencyWorld>,
    panel: Res<Panel>,
    mut segments: Query<(&SegmentOf, &mut ButtonVariant)>,
    selects: Query<(Entity, &SelectOf)>,
    children: Query<&Children>,
    list_rows: Query<(&OptionIndex, Has<Selected>)>,
    mut commands: Commands,
) {
    let glass = panel.glass();
    for (&SegmentOf(index, option), mut variant) in &mut segments {
        let chosen = SETTINGS[index].get(&world.settings, glass) == option;
        variant.set_if_neq(ButtonVariant::selected(chosen));
    }
    for (select, &SelectOf(index)) in &selects {
        let option = SETTINGS[index].get(&world.settings, glass);
        let unselected_row = children.iter_descendants(select).find(|row| {
            list_rows
                .get(*row)
                .is_ok_and(|(&OptionIndex(of), selected)| of == option && !selected)
        });
        if let Some(row) = unselected_row {
            commands.trigger(SetSelected {
                entity: select,
                row,
            });
        }
    }
}

/// Shows the dot and the reset button of every setting changed from its
/// default, for the picked material.
fn show_changes(
    world: Res<TranslucencyWorld>,
    panel: Res<Panel>,
    mut dots: Query<(&DotOf, &mut BackgroundColor)>,
    mut resets: Query<(&ResetOf, &mut Visibility)>,
) {
    let glass = panel.glass();
    for (&DotOf(index), mut colour) in &mut dots {
        let changed = SETTINGS[index].changed(&world.settings, glass);
        colour.set_if_neq(BackgroundColor(if changed { CHANGED } else { Color::NONE }));
    }
    for (&ResetOf(index), mut visibility) in &mut resets {
        visibility.set_if_neq(if SETTINGS[index].changed(&world.settings, glass) {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

/// Shows or hides a node, writing it only when that changes, so the UI isn't
/// laid out again every frame.
fn show_node(mut node: Mut<Node>, shown: bool) {
    let display = if shown { Display::Flex } else { Display::None };
    if node.display != display {
        node.display = display;
    }
}

/// The nodes of the panel and the places bar, apart from their rows.
type OverlayNodes = (With<Overlay>, Without<RowOf>, Without<PickerRow>);

/// Shows the panel unless it's hidden, and in it the settings of the chosen
/// tab that mean something for the picked material as it is.
fn show_tab(
    panel: Res<Panel>,
    world: Res<TranslucencyWorld>,
    mut overlays: Query<&mut Node, OverlayNodes>,
    mut rows: Query<(&RowOf, &mut Node), Without<PickerRow>>,
    mut picker: Query<&mut Node, With<PickerRow>>,
    mut tabs: Query<(&TabButton, &mut ButtonVariant)>,
) {
    for node in &mut overlays {
        show_node(node, !panel.hidden);
    }
    let glass = panel.glass();
    for (&RowOf(index), node) in &mut rows {
        let setting = &SETTINGS[index];
        show_node(
            node,
            setting.tab == panel.tab && setting.shown(&world.settings, glass),
        );
    }
    // The picker shows on a tab with settings of a material.
    let picks = SETTINGS
        .iter()
        .any(|setting| setting.tab == panel.tab && setting.of_material());
    for node in &mut picker {
        show_node(node, picks);
    }
    for (&TabButton(index), mut variant) in &mut tabs {
        variant.set_if_neq(ButtonVariant::selected(Tab::ALL[index] == panel.tab));
    }
}

/// Lights the button of the place the camera is at, and shows the line under
/// the one the explained setting is best seen from.
fn show_places(
    panel: Res<Panel>,
    cameras: Query<&Walker>,
    mut buttons: Query<(&PlaceButton, &mut ButtonVariant)>,
    mut hints: Query<(&HintOf, &mut Visibility)>,
) {
    let in_view = cameras.iter().find_map(Walker::place);
    for (&PlaceButton(index), mut variant) in &mut buttons {
        variant.set_if_neq(ButtonVariant::selected(in_view == Some(Place::ALL[index])));
    }
    let best = panel
        .explained
        .map(|index| SETTINGS[index].place_for(panel.glass()));
    for (&HintOf(index), mut visibility) in &mut hints {
        visibility.set_if_neq(if best == Some(Place::ALL[index]) {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}

/// Writes the texts of the panel: the explanation of the hovered setting.
fn show_texts(
    panel: Res<Panel>,
    mut texts: Query<(&PanelText, &mut Text)>,
    mut badge: Single<&mut BackgroundColor, With<Badge>>,
) {
    let explained = panel.explained.map(|index| &SETTINGS[index]);
    badge.set_if_neq(BackgroundColor(
        explained.map_or(Color::NONE, |setting| setting.applies.colour()),
    ));
    let glass = panel.glass();
    for (part, mut text) in &mut texts {
        let value = match (part, explained) {
            (PanelText::Subtitle, _) => panel.tab.subtitle().to_string(),
            (PanelText::Name, Some(setting)) if setting.of_material() => {
                format!("{} of {}", setting.label, glass.label().to_lowercase())
            }
            (PanelText::Name, Some(setting)) => setting.label.to_string(),
            (PanelText::Rust, Some(setting)) => setting.rust.to_string(),
            (PanelText::About, Some(setting)) => setting.about.to_string(),
            (PanelText::Where, Some(setting)) => {
                let default = setting.get(&Settings::default(), glass);
                let place = setting.place_for(glass);
                format!(
                    "Default {}. Best seen at {} (key {}).",
                    setting.options[default],
                    place.name(),
                    place.key()
                )
            }
            (PanelText::Applies, Some(setting)) => setting.applies.label().to_string(),
            (PanelText::Name, None) => "Hover over a setting".to_string(),
            (PanelText::About, None) => "to see what it does and where to look. The \
                                         settings of a material apply to the one \
                                         picked above. A dot marks a setting \
                                         changed from its default."
                .to_string(),
            (PanelText::Rust | PanelText::Where | PanelText::Applies, None) => {
                String::new()
            }
        };
        if text.0 != value {
            text.0 = value;
        }
    }
}

/// Captures the mouse for looking around on a left click on the world, and
/// frees it on Esc. A click on the panel or the places bar leaves the mouse
/// free for them.
fn capture_mouse(
    keys: Res<ButtonInput<KeyCode>>,
    buttons: Res<ButtonInput<MouseButton>>,
    overlays: Query<&Hovered, With<Overlay>>,
    mut cursor: Single<&mut CursorOptions, With<PrimaryWindow>>,
) {
    if keys.just_pressed(KeyCode::Escape) {
        **cursor = mouse(false);
    } else if buttons.just_pressed(MouseButton::Left)
        && !overlays.iter().any(|hovered| hovered.get())
    {
        **cursor = mouse(true);
    }
}
