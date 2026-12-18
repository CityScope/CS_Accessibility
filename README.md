> [!WARNING]
> **Archived project.** CityScope no longer maintains this repository or provides security updates. The code and documentation are here for reference. Review the dependencies before running the code.
>
> [Explore other CityScope projects](https://github.com/CityScope)

# CS_Accessibility
A Cityscope module for calculating accessibility metrics by walking and public transit.
Access to jobs, restaurants, education or any other amenity for which we have location information can be calculated.
Accessibility can be calculated by walking only or by a combination of walking and public transit.

This module makes use of the [urbanaccess](https://github.com/UDST/urbanaccess) and [pandana](https://github.com/UDST/pandana) modules of the [Urban Data Science Toolkit](https://github.com/UDST).
To run, go to the root folder in terminal and type:
```
python python/access_service_nx.py [TABLE_NAME]
```
where [TABLE_NAME] is the name of one of the cityscope tables on city I/O. eg. grasbrook
