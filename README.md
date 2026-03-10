
// 1. Define Area of Interest (AOI)
var geometry = ee.Geometry.Point([77.1025, 28.7041]); 
Map.centerObject(geometry, 10);

// 2. Load Sentinel-1 SAR Data (VV and VH)
var s1 = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(geometry)
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filterDate('2023-01-01', '2023-03-31') // Adjust dates as per your requirement
  .median();

var vv = s1.select('VV');
var vh = s1.select('VH');

// 3. Load Sentinel-2 and Calculate NDVI
function maskS2clouds(image) {
  var qa = image.select('QA60');
  var cloudBitMask = 1 << 10;
  var cirrusBitMask = 1 << 11;
  var mask = qa.bitAnd(cloudBitMask).eq(0).and(qa.bitAnd(cirrusBitMask).eq(0));
  return image.updateMask(mask).divide(10000);
}

var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(geometry)
  .filterDate('2023-01-01', '2023-03-31')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
  .map(maskS2clouds)
  .median();

var ndvi = s2.normalizedDifference(['B8', '4']).rename('NDVI');

// 4. Load Elevation (SRTM DEM)
var elevation = ee.Image('USGS/SRTMGL1_003').select('elevation').rename('Elevation');

// 5. Create a Multi-Band Image for Prediction
var predictionImage = ee.Image.cat([vv, vh, ndvi, elevation]);
var bands = ['VV', 'VH', 'NDVI', 'Elevation'];

// 6. Training Data
// IMPORTANT: Upload your CSV to GEE Assets and import it here
// Replace the path below with your actual Asset ID
var trainingData = ee.FeatureCollection('users/your_username/SoilMoisture_Dataset');

// If your CSV only has values and not coordinates, you need to sample 
// points from the map where ssm values are known. 
// If your CSV already has geometry, use it directly:
var training = predictionImage.sampleRegions({
  collection: trainingData,
  properties: ['ssm'],
  scale: 10
});

// 7. Train Random Forest Regressor
var classifier = ee.Classifier.smileRandomForest(100)
  .setOutputMode('REGRESSION')
  .train({
    features: training, 
    classProperty: 'ssm',   
    inputProperties: bands  
  });

// 8. Apply Prediction to the whole Image
var ssm_predicted = predictionImage.select(bands).classify(classifier);

// 9. Visualization
var ssmVis = {
  min: 2.0, 
  max: 6.0, 
  palette: ['red', 'orange', 'yellow', 'green', 'blue']
};

Map.addLayer(ssm_predicted, ssmVis, 'Predicted Soil Moisture (ssm)');
Map.addLayer(ndvi, {min: 0, max: 1, palette: ['brown', 'white', 'green']}, 'NDVI Layer');

// Print Model Analysis
print('Model Explanation:', classifier.explain());
