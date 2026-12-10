	char *date;
struct drm_device *drm_dev_alloc(const struct drm_driver *driver,
				 struct device *parent);
bool drm_dev_enter(struct drm_device *dev, int *idx);
void drm_dev_unplug(struct drm_device *dev);
int drm_dev_wedged_event(struct drm_device *dev, unsigned long method);
#define DRIVER_SYNCOBJ_TIMELINE BIT(6)
