$ErrorActionPreference = 'Stop'

$root = 'C:\Users\PRANAV\Documents\loksetu ml part'
$municipalPath = Join-Path $root 'municipal_training_set_1100.csv'
$sihPath = Join-Path $root 'sih_26043_problems_dataset_v2.csv'
$outputPath = Join-Path $root 'loksetu_combined_training_dataset.csv'

$columns = @(
    'complaint_id',
    'source_record_id',
    'description',
    'category',
    'secondary_category',
    'department_label',
    'priority_label',
    'reported_at',
    'city',
    'district',
    'block',
    'ward_number',
    'latitude',
    'longitude',
    'language_style',
    'country',
    'source_dataset',
    'is_synthetic',
    'duplicate_group_id',
    'split'
)

function Normalize-Category([string] $value) {
    if ([string]::IsNullOrWhiteSpace($value)) { return '' }
    $normalized = $value.Trim().ToLowerInvariant().Replace('-', '_').Replace(' ', '_')
    if ($normalized -in @('water_leak', 'water_leakage')) { return 'water_leakage' }
    if ($normalized -eq 'illegal_dumping') { return 'illegal_dumping' }
    return $normalized
}

function Normalize-Priority([string] $value) {
    if ([string]::IsNullOrWhiteSpace($value)) { return '' }
    return $value.Trim().ToLowerInvariant()
}

function New-CanonicalRow(
    [string] $complaintId,
    [string] $sourceRecordId,
    [string] $description,
    [string] $category,
    [string] $secondaryCategory,
    [string] $departmentLabel,
    [string] $priorityLabel,
    [string] $reportedAt,
    [string] $city,
    [string] $district,
    [string] $block,
    [string] $wardNumber,
    [string] $latitude,
    [string] $longitude,
    [string] $languageStyle,
    [string] $country,
    [string] $sourceDataset,
    [string] $isSynthetic,
    [string] $duplicateGroupId,
    [string] $split
) {
    [pscustomobject][ordered]@{
        complaint_id = $complaintId
        source_record_id = $sourceRecordId
        description = $description
        category = $category
        secondary_category = $secondaryCategory
        department_label = $departmentLabel
        priority_label = $priorityLabel
        reported_at = $reportedAt
        city = $city
        district = $district
        block = $block
        ward_number = $wardNumber
        latitude = $latitude
        longitude = $longitude
        language_style = $languageStyle
        country = $country
        source_dataset = $sourceDataset
        is_synthetic = $isSynthetic
        duplicate_group_id = $duplicateGroupId
        split = $split
    }
}

$rows = [System.Collections.Generic.List[object]]::new()
$municipalRows = Import-Csv -LiteralPath $municipalPath
foreach ($row in $municipalRows) {
    $category = Normalize-Category $row.issue_type
    $rows.Add((New-CanonicalRow `
        ('MUN-' + $row.report_id) `
        $row.report_id `
        $row.issue_description `
        $category `
        '' `
        $row.municipal_department `
        (Normalize-Priority $row.priority_level) `
        $row.report_datetime `
        $row.location_city `
        '' `
        '' `
        '' `
        $row.latitude `
        $row.longitude `
        'english' `
        $row.location_country `
        'municipal_training_set_1100' `
        'unknown' `
        '' `
        'unassigned'))
}

$sihRows = Import-Csv -LiteralPath $sihPath
foreach ($row in $sihRows) {
    $rows.Add((New-CanonicalRow `
        ('SIH-' + $row.issue_id) `
        $row.issue_id `
        $row.description `
        (Normalize-Category $row.primary_domain) `
        (Normalize-Category $row.secondary_domain) `
        '' `
        (Normalize-Priority $row.urgency) `
        $row.reported_date `
        '' `
        $row.district `
        $row.block `
        '' `
        $row.latitude `
        $row.longitude `
        $row.language_style `
        'India' `
        'sih_26043_problems_dataset_v2' `
        'true' `
        '' `
        $row.split))
}

$rows | Select-Object $columns | Export-Csv -LiteralPath $outputPath -NoTypeInformation -Encoding utf8
Write-Output ('Created ' + $outputPath + ' with ' + $rows.Count + ' rows.')
