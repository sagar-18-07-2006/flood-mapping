import sys
import matplotlib.pyplot as plt
import rasterio

path = sys.argv[1]

with rasterio.open(path) as src:
    image = src.read(1, masked=True)
    print("Dimensions:", src.width, "×", src.height)
    print("CRS:", src.crs)
    print("Data type:", src.dtypes[0])
    print("NoData value:", src.nodata)

plt.imshow(image, cmap="gray")
plt.colorbar()
plt.title(path)
plt.show()